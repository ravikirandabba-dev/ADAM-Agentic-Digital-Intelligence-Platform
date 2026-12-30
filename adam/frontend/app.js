/**
 * ADAM Desktop Frontend Controller
 * Manages WebSocket communication, Web Audio streaming, PTT speech recognition,
 * real-time lifecycle states, interruption handling, and telemetry.
 */

// Audio streaming pipeline
let audioCtx = null;
let currentSourceNode = null;
let audioQueue = [];
let isPlayingAudio = false;
let currentActiveTurnId = null;

// Speech Recognition (Push to Talk)
let recognition = null;
let isRecording = false;
let pttStartTime = 0;

// WebSocket
let ws = null;
let currentAssistantBubble = null;

// DOM Elements
const stateBadge = document.getElementById("stateBadge");
const stateText = document.getElementById("stateText");
const voiceBadge = document.getElementById("voiceBadge");
const voiceText = document.getElementById("voiceText");
const metricTranscription = document.getElementById("metricTranscription");
const metricModel = document.getElementById("metricModel");
const metricAudio = document.getElementById("metricAudio");
const chatFeed = document.getElementById("chatFeed");
const userInput = document.getElementById("userInput");
const btnSend = document.getElementById("btnSend");
const btnStop = document.getElementById("btnStop");
const btnPtt = document.getElementById("btnPtt");
const pttText = document.getElementById("pttText");
const btnVoiceTest = document.getElementById("btnVoiceTest");
const btnDemoSkill = document.getElementById("btnDemoSkill");
const errorToast = document.getElementById("errorToast");
const toastMessage = document.getElementById("toastMessage");
const toastHint = document.getElementById("toastHint");
const btnDismissToast = document.getElementById("btnDismissToast");

// ============================================================================
// Lifecycle State Manager
// ============================================================================
function setState(state) {
  stateBadge.className = "state-badge";
  switch (state.toLowerCase()) {
    case "idle":
      stateBadge.classList.add("state-idle");
      stateText.textContent = "IDLE";
      break;
    case "listening":
      stateBadge.classList.add("state-listening");
      stateText.textContent = "LISTENING";
      break;
    case "transcribing":
      stateBadge.classList.add("state-transcribing");
      stateText.textContent = "TRANSCRIBING";
      break;
    case "thinking":
      stateBadge.classList.add("state-thinking");
      stateText.textContent = "THINKING";
      break;
    case "speaking":
      stateBadge.classList.add("state-speaking");
      stateText.textContent = "SPEAKING";
      break;
    case "error":
      stateBadge.classList.add("state-error");
      stateText.textContent = "ERROR";
      break;
    default:
      stateBadge.classList.add("state-idle");
      stateText.textContent = state.toUpperCase();
  }
}

// ============================================================================
// Error Notifications
// ============================================================================
function showError(msg, hint = "") {
  toastMessage.textContent = msg;
  toastHint.textContent = hint;
  errorToast.classList.remove("hidden");
  setState("error");
}

btnDismissToast.addEventListener("click", () => {
  errorToast.classList.add("hidden");
  if (stateText.textContent === "ERROR") {
    setState("idle");
  }
});

// ============================================================================
// Web Audio Streaming & Strict Cancellation
// ============================================================================
function initAudio() {
  if (!audioCtx) {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AudioContextClass();
  }
  if (audioCtx.state === "suspended") {
    audioCtx.resume();
  }
}

function stopAllAudio() {
  // Clear upcoming chunks
  audioQueue = [];
  isPlayingAudio = false;

  // Stop current playing node immediately
  if (currentSourceNode) {
    try {
      currentSourceNode.stop();
      currentSourceNode.disconnect();
    } catch (e) {
      // Ignored if already ended
    }
    currentSourceNode = null;
  }
}

async function enqueueAudioChunk(base64Data, turnId) {
  // Discard chunk if turn was cancelled or superseded
  if (turnId !== currentActiveTurnId) {
    return;
  }

  initAudio();
  const rawBytes = Uint8Array.from(atob(base64Data), c => c.charCodeAt(0));

  try {
    const audioBuffer = await audioCtx.decodeAudioData(rawBytes.buffer.slice(0));
    if (turnId !== currentActiveTurnId) return; // double check after decode

    audioQueue.push({ buffer: audioBuffer, turnId: turnId });
    if (!isPlayingAudio) {
      playNextChunk();
    }
  } catch (err) {
    console.error("Audio chunk decode error:", err);
  }
}

function playNextChunk() {
  if (audioQueue.length === 0) {
    isPlayingAudio = false;
    return;
  }

  const item = audioQueue.shift();
  if (item.turnId !== currentActiveTurnId) {
    // Drop stale chunk
    playNextChunk();
    return;
  }

  isPlayingAudio = true;
  const source = audioCtx.createBufferSource();
  source.buffer = item.buffer;
  source.connect(audioCtx.destination);
  currentSourceNode = source;

  source.onended = () => {
    if (currentSourceNode === source) {
      currentSourceNode = null;
    }
    playNextChunk();
  };

  source.start();
}

// ============================================================================
// WebSocket Connection
// ============================================================================
function connectWebSocket() {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${protocol}//${window.location.host}/ws/conversation`;

  ws = new WebSocket(wsUrl);

  ws.onopen = () => {
    console.log("[ADAM] Connected to conversation WebSocket.");
  };

  ws.onmessage = async (event) => {
    const data = JSON.parse(event.data);

    switch (data.type) {
      case "init":
        updateConfigBadge(data.status);
        setState(data.state || "idle");
        break;

      case "state_change":
        if (data.turn_id) currentActiveTurnId = data.turn_id;
        setState(data.state);

        if (data.state === "thinking") {
          currentAssistantBubble = appendMessage("assistant", "...");
        }
        break;

      case "text_delta":
        if (data.turn_id === currentActiveTurnId && currentAssistantBubble) {
          if (currentAssistantBubble.textContent === "...") {
            currentAssistantBubble.textContent = "";
          }
          currentAssistantBubble.textContent += data.delta;
          chatFeed.scrollTop = chatFeed.scrollHeight;
        }
        break;

      case "audio_chunk":
        if (data.turn_id === currentActiveTurnId) {
          await enqueueAudioChunk(data.chunk, data.turn_id);
        }
        break;

      case "turn_complete":
        if (data.turn_id === currentActiveTurnId) {
          if (currentAssistantBubble && data.text) {
            // Render basic markdown tables if present
            currentAssistantBubble.innerHTML = formatMarkdown(data.text);
          }
          if (data.metrics) {
            updateMetrics(data.metrics);
          }
          setState(data.state || "idle");
        }
        break;

      case "cancelled":
        stopAllAudio();
        currentActiveTurnId = null;
        setState("idle");
        if (currentAssistantBubble && currentAssistantBubble.textContent === "...") {
          currentAssistantBubble.textContent = "[Action Cancelled]";
        }
        break;

      case "error":
        stopAllAudio();
        showError(data.message, "Check server logs or .env configuration.");
        setState("error");
        break;
    }
  };

  ws.onclose = () => {
    console.warn("[ADAM] WebSocket closed. Retrying in 2 seconds...");
    setTimeout(connectWebSocket, 2000);
  };

  ws.onerror = (err) => {
    console.error("[ADAM] WebSocket error:", err);
  };
}

// ============================================================================
// UI Updates & Chat Display
// ============================================================================
function updateConfigBadge(status) {
  if (status.voice && status.voice.ready) {
    voiceBadge.innerHTML = `<span class="voice-icon">🟢</span> <span>Alexander Kensington Ready</span>`;
  } else {
    voiceBadge.innerHTML = `<span class="voice-icon">🟡</span> <span>Voice Key Required in .env</span>`;
  }
}

function updateMetrics(metrics) {
  if (metrics.transcription_ms !== undefined) {
    metricTranscription.textContent = `${metrics.transcription_ms} ms`;
  }
  if (metrics.model_ms !== undefined) {
    metricModel.textContent = `${metrics.model_ms} ms`;
  }
  if (metrics.first_audio_ms !== undefined) {
    metricAudio.textContent = `${metrics.first_audio_ms} ms`;
  }
}

function appendMessage(role, text) {
  const bubble = document.createElement("div");
  bubble.className = `message-bubble ${role === "user" ? "message-user" : "message-assistant"}`;
  bubble.textContent = text;
  chatFeed.appendChild(bubble);
  chatFeed.scrollTop = chatFeed.scrollHeight;
  return bubble;
}

function formatMarkdown(text) {
  // Simple clean markdown converter for headings, bold, and tables
  let html = text
    .replace(/^### (.*$)/gim, "<h3>$1</h3>")
    .replace(/\*\*(.*?)\*\*/gim, "<strong>$1</strong>")
    .replace(/\n/gim, "<br>");

  // Check if contains markdown table
  if (text.includes("|")) {
    const lines = text.split("\n");
    let tableHtml = "<table>";
    let inTable = false;
    for (let line of lines) {
      line = line.trim();
      if (line.startsWith("|") && line.endsWith("|")) {
        if (line.includes("---")) continue; // skip separator
        inTable = true;
        const cells = line.split("|").slice(1, -1);
        tableHtml += "<tr>" + cells.map(c => `<td>${c.trim()}</td>`).join("") + "</tr>";
      }
    }
    if (inTable) {
      tableHtml += "</table>";
      html = tableHtml;
    }
  }
  return html;
}

// ============================================================================
// Actions & Handlers
// ============================================================================
function sendUserText(text) {
  if (!text || !ws || ws.readyState !== WebSocket.OPEN) return;

  initAudio();
  stopAllAudio();
  currentActiveTurnId = null;

  appendMessage("user", text);
  ws.send(JSON.stringify({
    type: "user_text",
    text: text
  }));
  userInput.value = "";
}

btnSend.addEventListener("click", () => {
  sendUserText(userInput.value.trim());
});

userInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    sendUserText(userInput.value.trim());
  }
});

// Emergency Stop Button
btnStop.addEventListener("click", () => {
  stopAllAudio();
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "stop" }));
  }
  setState("idle");
});

// Voice Test Button
btnVoiceTest.addEventListener("click", () => {
  initAudio();
  stopAllAudio();
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "voice_test" }));
  }
});

// Demo Skill Button
btnDemoSkill.addEventListener("click", () => {
  const sampleNotes = "Turn these notes into a daily plan:\n- Review team code PRs\n- Finish ADAM voice pipeline and tests\n- Sync with Ravi on architecture roadmap\n- Organize tomorrow's task sprint";
  sendUserText(sampleNotes);
});

// ============================================================================
// Push to Talk (Web Speech API with Fallback)
// ============================================================================
function setupSpeechRecognition() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    btnPtt.title = "Web Speech API not supported in this browser. Please type your message.";
    btnPtt.style.opacity = "0.5";
    return;
  }

  recognition = new SpeechRec();
  recognition.continuous = false;
  recognition.interimResults = false;
  recognition.lang = "en-IN";

  recognition.onstart = () => {
    isRecording = true;
    pttStartTime = performance.now();
    btnPtt.classList.add("active");
    pttText.textContent = "Listening...";
    setState("listening");
  };

  recognition.onresult = (event) => {
    const transcript = event.results[0][0].transcript;
    const durationMs = performance.now() - pttStartTime;
    setState("transcribing");

    if (transcript && ws && ws.readyState === WebSocket.OPEN) {
      appendMessage("user", transcript);
      ws.send(JSON.stringify({
        type: "voice_transcription",
        text: transcript,
        duration_ms: durationMs
      }));
    }
  };

  recognition.onerror = (event) => {
    console.warn("Speech recognition error:", event.error);
    btnPtt.classList.remove("active");
    pttText.textContent = "Push to Talk";
    isRecording = false;
    setState("idle");
  };

  recognition.onend = () => {
    btnPtt.classList.remove("active");
    pttText.textContent = "Push to Talk";
    isRecording = false;
  };
}

btnPtt.addEventListener("click", () => {
  if (!recognition) {
    showError("Speech Recognition not supported in this browser.", "Please run in Microsoft Edge or Google Chrome, or type your message.");
    return;
  }

  initAudio();
  if (!isRecording) {
    stopAllAudio();
    try {
      recognition.start();
    } catch (e) {
      console.warn("Recognition already active");
    }
  } else {
    recognition.stop();
  }
});

// Initialize on Load
window.addEventListener("DOMContentLoaded", () => {
  setupSpeechRecognition();
  connectWebSocket();
});
