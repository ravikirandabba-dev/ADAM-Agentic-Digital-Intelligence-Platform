"""
Replaceable Conversation Model Adapters for ADAM.
Supports Google Gemini, OpenAI, Anthropic Claude, and Local models (Ollama).
Provides streaming responses with cancellation token checks.
If no key is configured, informs the user clearly and NEVER mocks an AI conversation.
"""

from abc import ABC, abstractmethod
import asyncio
from collections.abc import Mapping
import json
import threading
import time
from typing import AsyncGenerator, List, Dict, Any, Optional, Tuple
import httpx
from adam.config import Settings
from adam.security import sanitize_error_message
from adam.voice import CancellationToken


class ProviderFailureError(RuntimeError):
    """
    Structured provider failure preserved across adapters for future model routing.
    Subclasses RuntimeError so existing callers catching RuntimeError remain compatible.
    Never exposes raw secrets or original exception text in str(err).
    """

    def __init__(
        self,
        *,
        provider: str,
        reason: str,
        fallback_eligible: bool,
        safe_message: str,
        executed_results: Optional[List[Any]] = None,
        original_error: Optional[BaseException] = None,
    ):
        super().__init__(safe_message)
        self.provider = str(provider)
        self.reason = str(reason)
        self.fallback_eligible = bool(fallback_eligible)
        self.executed_results: List[Any] = list(executed_results) if executed_results else []
        self.safe_message = str(safe_message)
        self._original_error = original_error


def _classify_gemini_failure(err: BaseException) -> Tuple[str, bool]:
    """
    Classifies a Gemini error into (reason, fallback_eligible).
    Unknown errors fail closed (fallback_eligible=False).
    """
    if isinstance(err, asyncio.TimeoutError):
        return "timeout", True

    msg = str(err).lower()

    # Non-fallback errors: auth, permissions, billing config, bad requests, missing model
    if any(tok in msg for tok in ("401", "403", "unauthorized", "invalid api key", "invalid_key", "permission denied", "forbidden")):
        return "auth_error", False
    if any(tok in msg for tok in ("402", "payment required", "payment_required", "billing account", "billing disabled", "billing not enabled", "enable billing")):
        return "billing_error", False
    if any(tok in msg for tok in ("400", "404", "invalid argument", "not found", "bad request")):
        return "invalid_request", False

    # Daily quota exhaustion (requires specific quota evidence, never bare 'billing')
    if any(tok in msg for tok in ("per day", "perday", "requests per day", "daily quota", "generaterequestsperday")) or (
        "exceeded your current quota" in msg and any(q in msg for q in ("429", "resource_exhausted", "quota", "free tier", "limit"))
    ):
        return "daily_quota", True

    # Generic billing error without quota-exhaustion evidence fails closed
    if "billing" in msg:
        return "billing_error", False

    # Transient per-minute rate limiting
    if any(tok in msg for tok in ("429", "rate limit", "too many requests", "resource_exhausted")):
        return "rate_limit", True

    # Temporary upstream outages
    if any(tok in msg for tok in ("503", "504", "service unavailable", "gateway timeout", "temporarily unavailable", "overloaded")):
        return "service_unavailable", True

    # Network & timeout failures
    if any(tok in msg for tok in ("timeout", "timed out", "deadline exceeded")):
        return "timeout", True
    if any(tok in msg for tok in ("connection", "network", "dns", "connecterror", "remotedisconnected", "socket", "broken pipe")):
        return "network", True

    # Fail closed: unknown errors are NOT silently treated as fallback-eligible
    return "unknown", False


class BaseConversationModel(ABC):
    @property
    @abstractmethod
    def provider_name(self) -> str:
        pass

    @property
    def model_name(self) -> str:
        return "unknown"

    @abstractmethod
    def is_configured(self) -> bool:
        pass

    @abstractmethod
    async def stream_response(
        self,
        messages: List[Dict[str, str]],
        system_instruction: str,
        cancel_token: Optional[CancellationToken] = None
    ) -> AsyncGenerator[str, None]:
        """Yields text tokens as they arrive. Respects cancel_token."""
        pass

    async def run_with_tools(
        self,
        messages: List[Dict[str, str]],
        system_instruction: str,
        registry: Any,
        cancel_token: Optional[CancellationToken] = None,
        max_tool_calls: int = 3,
        timeout_seconds: float = 30.0,
    ) -> Tuple[str, List[Any]]:
        """
        Default tool-execution fallback for providers without native function calling yet.
        Streams a normal response with zero executed tools.
        """
        tokens: List[str] = []
        async for token in self.stream_response(messages, system_instruction, cancel_token):
            tokens.append(token)
        return "".join(tokens), []


class UnconfiguredModelAdapter(BaseConversationModel):
    @property
    def provider_name(self) -> str:
        return "Unconfigured"

    def is_configured(self) -> bool:
        return False

    async def stream_response(
        self,
        messages: List[Dict[str, str]],
        system_instruction: str,
        cancel_token: Optional[CancellationToken] = None
    ) -> AsyncGenerator[str, None]:
        msg = (
            "No conversation model API key is configured yet in .env.\n\n"
            "To enable live conversational intelligence, set one of the following in C:\\ADAM\\.env:\n"
            "• GEMINI_API_KEY (Recommended for fast low-latency response)\n"
            "• OPENAI_API_KEY\n"
            "• ANTHROPIC_API_KEY\n\n"
            "Note: The Alexander Kensington voice test and modular skills engine are fully operational."
        )
        yield msg


class GeminiModelAdapter(BaseConversationModel):
    def __init__(self):
        self.api_key = Settings.get_gemini_api_key()
        self.model_id = Settings.GEMINI_MODEL
        self._client: Any = None
        self._client_api_key: Optional[str] = None
        self._client_lock = threading.Lock()

    @property
    def provider_name(self) -> str:
        return "Google Gemini"

    @property
    def model_name(self) -> str:
        return self.model_id

    def is_configured(self) -> bool:
        return bool(self.api_key)

    async def stream_response(
        self,
        messages: List[Dict[str, str]],
        system_instruction: str,
        cancel_token: Optional[CancellationToken] = None
    ) -> AsyncGenerator[str, None]:
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is not configured in .env.")

        # Use x-goog-api-key header (NEVER pass API key in URL query string)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_id}:streamGenerateContent?alt=sse"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

        # Format Gemini contents
        contents = []
        for m in messages:
            role = "user" if m.get("role") == "user" else "model"
            contents.append({
                "role": role,
                "parts": [{"text": m.get("content", "")}]
            })

        payload = {
            "contents": contents,
            "systemInstruction": {
                "parts": [{"text": system_instruction}]
            },
            "generationConfig": {
                "temperature": 0.7,
                "maxOutputTokens": 1024
            }
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                if response.status_code != 200:
                    await response.aread()
                    safe_msg = sanitize_error_message(
                        f"HTTP {response.status_code}",
                        fallback=f"Google Gemini returned status {response.status_code}, sir.",
                        service_name="Google Gemini",
                    )
                    raise RuntimeError(safe_msg)

                async for line in response.aiter_lines():
                    if cancel_token and cancel_token.is_cancelled:
                        break
                    line = line.strip()
                    if line.startswith("data: "):
                        data_str = line[6:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            chunk_data = json.loads(data_str)
                            candidates = chunk_data.get("candidates", [])
                            if candidates:
                                parts = candidates[0].get("content", {}).get("parts", [])
                                for p in parts:
                                    text_part = p.get("text", "")
                                    if text_part:
                                        yield text_part
                        except Exception:
                            continue

    def _get_client(self, timeout_ms: int = 20000) -> Any:
        """Thread-safe lazy initialization and reuse of google-genai Client with bounded HTTP timeout."""
        with self._client_lock:
            if self._client is None or self._client_api_key != self.api_key:
                from google import genai
                from google.genai import types

                self._client = genai.Client(
                    api_key=self.api_key,
                    http_options=types.HttpOptions(timeout=max(2000, int(timeout_ms))),
                )
                self._client_api_key = self.api_key
            return self._client

    def _call_genai_sync(self, contents: List[Any], config: Any) -> Any:
        """Executes one synchronous Gemini generate_content call using the cached google-genai Client."""
        client = self._get_client()
        return client.models.generate_content(
            model=self.model_id,
            contents=contents,
            config=config,
        )

    @staticmethod
    def _is_transient_gemini_error(err: Exception) -> bool:
        """Returns True only for short-lived transient errors (never auth, bad-request, or daily quota exhaustion)."""
        msg = str(err).lower()
        non_retryable = (
            "400", "401", "403", "404",
            "invalid api key", "unauthorized", "permission denied", "forbidden", "invalid argument",
            "per day", "perday", "exceeded your current quota", "billing",
        )
        if any(token in msg for token in non_retryable):
            return False
        retryable = ("429", "503", "504", "rate limit", "temporarily unavailable", "connection reset", "connection aborted", "connecterror", "remotedisconnected")
        return any(token in msg for token in retryable)

    @staticmethod
    def _build_function_response_part(types_mod: Any, fc: Any, response_payload: Dict[str, Any]) -> Any:
        """Pairs FunctionResponse with FunctionCall.id when present (required for parallel same-tool calls)."""
        fc_id = getattr(fc, "id", None)
        if fc_id:
            return types_mod.Part(
                function_response=types_mod.FunctionResponse(
                    id=str(fc_id),
                    name=fc.name,
                    response=response_payload,
                )
            )
        return types_mod.Part.from_function_response(name=fc.name, response=response_payload)

    @staticmethod
    def _normalize_fc_args(fc: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Safely normalizes Gemini FunctionCall.args without crashing on malformed payloads."""
        raw = getattr(fc, "args", None)
        if raw is None:
            return {}, None
        if isinstance(raw, Mapping):
            try:
                return dict(raw), None
            except Exception:
                return None, "Tool call arguments could not be parsed as an object."
        return None, "Tool call arguments must be an object/mapping."

    @staticmethod
    def _extract_text_from_response(response: Any) -> str:
        """Safely extracts spoken text parts from a google-genai response object."""
        texts: List[str] = []
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            content = getattr(candidates[0], "content", None)
            parts = getattr(content, "parts", None) or []
            for p in parts:
                t = getattr(p, "text", None)
                if t:
                    texts.append(str(t))
        if not texts:
            resp_text = getattr(response, "text", None)
            if resp_text:
                texts.append(str(resp_text))
        return " ".join(s.strip() for s in texts if s and s.strip()).strip()

    @staticmethod
    def _extract_function_calls(response: Any) -> List[Any]:
        """Extracts requested FunctionCall objects from a google-genai response."""
        calls: List[Any] = []
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            content = getattr(candidates[0], "content", None)
            parts = getattr(content, "parts", None) or []
            for p in parts:
                fc = getattr(p, "function_call", None)
                if fc is not None and getattr(fc, "name", None):
                    calls.append(fc)
        if not calls:
            direct = getattr(response, "function_calls", None) or []
            for fc in direct:
                if getattr(fc, "name", None):
                    calls.append(fc)
        return calls

    async def run_with_tools(
        self,
        messages: List[Dict[str, str]],
        system_instruction: str,
        registry: Any,
        cancel_token: Optional[CancellationToken] = None,
        max_tool_calls: int = 3,
        timeout_seconds: float = 30.0,
    ) -> Tuple[str, List[Any]]:
        """
        Native Gemini function-calling loop using google-genai SDK.
        - Disables automatic SDK execution so EVERY call passes through ToolRegistry
          validation, permission checks, confirmation gates, and cancellation.
        - Strictly bounded to `max_tool_calls` executions per user request.
        - Sends real tool outputs back to Gemini for a grounded natural-language reply.
        """
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is not configured in .env.")

        from google.genai import types

        deadline = time.monotonic() + max(1.0, float(timeout_seconds))
        executed_results: List[Any] = []
        seen_call_payloads: Dict[Tuple[str, str], Dict[str, Any]] = {}
        tool_call_count = 0

        contents: List[Any] = []
        for m in messages:
            role = "user" if m.get("role") == "user" else "model"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=str(m.get("content", "")))],
                )
            )

        gemini_tools = registry.get_gemini_tools() if registry is not None else []
        base_afc = types.AutomaticFunctionCallingConfig(disable=True)

        async def _invoke_model(use_tools: bool) -> Any:
            cfg = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.7,
                max_output_tokens=1024,
                tools=gemini_tools if (use_tools and gemini_tools) else None,
                automatic_function_calling=base_afc,
            )
            max_attempts = 2
            last_err: Optional[Exception] = None
            for attempt in range(max_attempts):
                if cancel_token and cancel_token.is_cancelled:
                    raise asyncio.CancelledError("Cancelled before model call.")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise asyncio.TimeoutError("Request deadline exceeded.")
                try:
                    return await asyncio.wait_for(
                        asyncio.to_thread(self._call_genai_sync, contents, cfg),
                        timeout=remaining,
                    )
                except Exception as exc:
                    last_err = exc
                    if (
                        attempt + 1 < max_attempts
                        and self._is_transient_gemini_error(exc)
                        and not (cancel_token and cancel_token.is_cancelled)
                        and (deadline - time.monotonic()) >= 2.0
                    ):
                        await asyncio.sleep(0.5)
                        continue
                    raise
            if last_err is not None:
                raise last_err

        try:
            for _round in range(max_tool_calls + 1):
                if cancel_token and cancel_token.is_cancelled:
                    return "", executed_results

                allow_tools = tool_call_count < max_tool_calls
                response = await _invoke_model(use_tools=allow_tools)

                if cancel_token and cancel_token.is_cancelled:
                    return "", executed_results

                func_calls = self._extract_function_calls(response) if allow_tools else []
                if not func_calls:
                    final_text = self._extract_text_from_response(response)
                    if not final_text and executed_results:
                        final_text = executed_results[-1].spoken_summary
                    return final_text, executed_results

                # Preserve the model's exact Content (including function calls / signatures)
                candidates = getattr(response, "candidates", None) or []
                if candidates and getattr(candidates[0], "content", None) is not None:
                    contents.append(candidates[0].content)
                else:
                    fallback_parts = []
                    for fc in func_calls:
                        norm_args, _ = self._normalize_fc_args(fc)
                        fallback_parts.append(
                            types.Part.from_function_call(name=fc.name, args=norm_args or {})
                        )
                    contents.append(types.Content(role="model", parts=fallback_parts))

                response_parts: List[Any] = []
                for fc in func_calls:
                    if cancel_token and cancel_token.is_cancelled:
                        return "", executed_results

                    if tool_call_count >= max_tool_calls:
                        response_parts.append(
                            self._build_function_response_part(
                                types,
                                fc,
                                {
                                    "status": "limit_reached",
                                    "success": False,
                                    "summary": f"Maximum of {max_tool_calls} tool calls reached for this request.",
                                },
                            )
                        )
                        continue

                    args_dict, args_err = self._normalize_fc_args(fc)
                    if args_err is not None or args_dict is None:
                        tool_call_count += 1
                        response_parts.append(
                            self._build_function_response_part(
                                types,
                                fc,
                                {
                                    "status": "error",
                                    "success": False,
                                    "error": args_err or "Invalid tool arguments.",
                                    "summary": "The tool arguments were not valid, sir.",
                                },
                            )
                        )
                        continue

                    try:
                        canonical_args = json.dumps(args_dict, sort_keys=True, default=str)
                    except Exception:
                        canonical_args = repr(args_dict)
                    call_key = (fc.name, canonical_args)

                    if call_key in seen_call_payloads:
                        dup_payload = dict(seen_call_payloads[call_key])
                        dup_payload["duplicate_call_skipped"] = True
                        response_parts.append(
                            self._build_function_response_part(types, fc, dup_payload)
                        )
                        continue

                    tool_call_count += 1
                    tool_result = await registry.execute(
                        fc.name,
                        args_dict,
                        cancel_token=cancel_token,
                    )
                    executed_results.append(tool_result)
                    payload = tool_result.to_model_payload()
                    seen_call_payloads[call_key] = payload
                    response_parts.append(
                        self._build_function_response_part(types, fc, payload)
                    )

                contents.append(types.Content(role="user", parts=response_parts))

                # If we hit the tool budget on this round, make one final tool-free synthesis turn
                if tool_call_count >= max_tool_calls:
                    if cancel_token and cancel_token.is_cancelled:
                        return "", executed_results
                    final_resp = await _invoke_model(use_tools=False)
                    if cancel_token and cancel_token.is_cancelled:
                        return "", executed_results
                    final_text = self._extract_text_from_response(final_resp)
                    if not final_text and executed_results:
                        final_text = executed_results[-1].spoken_summary
                    return final_text, executed_results

            fallback_text = executed_results[-1].spoken_summary if executed_results else ""
            return fallback_text, executed_results

        except asyncio.CancelledError:
            return "", executed_results
        except asyncio.TimeoutError as e:
            safe_msg = sanitize_error_message("timeout", service_name="Google Gemini")
            raise ProviderFailureError(
                provider="gemini",
                reason="timeout",
                fallback_eligible=True,
                executed_results=list(executed_results),
                safe_message=safe_msg,
                original_error=e,
            )
        except Exception as e:
            reason, fallback_eligible = _classify_gemini_failure(e)
            safe_msg = sanitize_error_message(
                e,
                fallback="I had trouble reaching Google Gemini right now, sir.",
                service_name="Google Gemini",
            )
            raise ProviderFailureError(
                provider="gemini",
                reason=reason,
                fallback_eligible=fallback_eligible,
                executed_results=list(executed_results),
                safe_message=safe_msg,
                original_error=e,
            )


class OpenAIModelAdapter(BaseConversationModel):
    def __init__(self):
        self.api_key = Settings.get_openai_api_key()
        self.model_id = Settings.OPENAI_MODEL

    @property
    def provider_name(self) -> str:
        return "OpenAI"

    @property
    def model_name(self) -> str:
        return self.model_id

    def is_configured(self) -> bool:
        return bool(self.api_key)

    async def stream_response(
        self,
        messages: List[Dict[str, str]],
        system_instruction: str,
        cancel_token: Optional[CancellationToken] = None
    ) -> AsyncGenerator[str, None]:
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is not configured in .env.")

        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        formatted_msgs = [{"role": "system", "content": system_instruction}]
        for m in messages:
            formatted_msgs.append({"role": m.get("role", "user"), "content": m.get("content", "")})

        payload = {
            "model": self.model_id,
            "messages": formatted_msgs,
            "stream": True,
            "temperature": 0.7
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                if response.status_code != 200:
                    await response.aread()
                    safe_msg = sanitize_error_message(
                        f"HTTP {response.status_code}",
                        fallback=f"OpenAI returned status {response.status_code}, sir.",
                        service_name="OpenAI",
                    )
                    raise RuntimeError(safe_msg)

                async for line in response.aiter_lines():
                    if cancel_token and cancel_token.is_cancelled:
                        break
                    line = line.strip()
                    if line.startswith("data: "):
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                            delta = chunk.get("choices", [{}])[0].get("delta", {})
                            token = delta.get("content", "")
                            if token:
                                yield token
                        except Exception:
                            continue


class AnthropicModelAdapter(BaseConversationModel):
    def __init__(self):
        self.api_key = Settings.get_anthropic_api_key()
        self.model_id = Settings.ANTHROPIC_MODEL

    @property
    def provider_name(self) -> str:
        return "Anthropic Claude"

    @property
    def model_name(self) -> str:
        return self.model_id

    def is_configured(self) -> bool:
        return bool(self.api_key)

    async def stream_response(
        self,
        messages: List[Dict[str, str]],
        system_instruction: str,
        cancel_token: Optional[CancellationToken] = None
    ) -> AsyncGenerator[str, None]:
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY is not configured in .env.")

        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json"
        }

        formatted_msgs = []
        for m in messages:
            formatted_msgs.append({"role": m.get("role", "user"), "content": m.get("content", "")})

        payload = {
            "model": self.model_id,
            "system": system_instruction,
            "messages": formatted_msgs,
            "stream": True,
            "max_tokens": 1024
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                if response.status_code != 200:
                    await response.aread()
                    safe_msg = sanitize_error_message(
                        f"HTTP {response.status_code}",
                        fallback=f"Anthropic returned status {response.status_code}, sir.",
                        service_name="Anthropic",
                    )
                    raise RuntimeError(safe_msg)

                async for line in response.aiter_lines():
                    if cancel_token and cancel_token.is_cancelled:
                        break
                    line = line.strip()
                    if line.startswith("data: "):
                        data_str = line[6:].strip()
                        try:
                            chunk = json.loads(data_str)
                            if chunk.get("type") == "content_block_delta":
                                text = chunk.get("delta", {}).get("text", "")
                                if text:
                                    yield text
                        except Exception:
                            continue


def get_model_adapter() -> BaseConversationModel:
    """Factory to get the configured conversation model adapter."""
    Settings.reload()
    provider = Settings.LLM_PROVIDER.lower()

    if provider == "gemini" and Settings.get_gemini_api_key():
        return GeminiModelAdapter()
    elif provider == "openai" and Settings.get_openai_api_key():
        return OpenAIModelAdapter()
    elif provider == "anthropic" and Settings.get_anthropic_api_key():
        return AnthropicModelAdapter()

    # Auto-detection if provider is 'auto' or 'none'
    if Settings.get_gemini_api_key():
        return GeminiModelAdapter()
    if Settings.get_openai_api_key():
        return OpenAIModelAdapter()
    if Settings.get_anthropic_api_key():
        return AnthropicModelAdapter()

    return UnconfiguredModelAdapter()
