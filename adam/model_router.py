"""
Central Hybrid Model Router for ADAM (Phase 2A — Stage 3).
Routes conversation & tool-calling turns between:
- Primary: Google Gemini (GeminiModelAdapter)
- Fallback: Local Ollama (OllamaModelAdapter)

Architecture & Safety Guarantees:
- Long-lived, thread-safe object designed to be reused across conversation turns.
- Fallback triggers ONLY on ProviderFailureError with fallback_eligible=True
  (rate_limit, daily_quota, service_unavailable, network, timeout).
- Auth errors, billing errors, invalid requests, tool validation errors, permission
  denials, cancellation, and unknown errors NEVER trigger silent fallback.
- Monotonic-clock cooldown with bounded exponential backoff for transient failures
  and a significantly longer cooldown for daily quota exhaustion.
- Automatic recovery back to Gemini once cooldown expires.
- Duplicate-execution prevention: if Gemini executed at least one tool before failing,
  Ollama is invoked STRICTLY in synthesis-only mode (allow_tools=False) with those
  existing verified results so no action is ever executed twice.
- Never sleeps on the event loop, never swallows CancelledError, and never exposes
  API keys, prompts, or conversation contents in status or diagnostics.
"""

import asyncio
import threading
import time
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

from adam.config import Settings
from adam.diagnostics import DiagnosticTracker
from adam.models import BaseConversationModel, GeminiModelAdapter, ProviderFailureError
from adam.ollama_adapter import OllamaModelAdapter
from adam.voice import CancellationToken

UNAVAILABLE_MESSAGE = (
    "I can't reach Gemini right now, and my local backup model isn't available, sir. "
    "Basic desktop commands are still available."
)

DEFAULT_MAX_TRANSIENT_COOLDOWN_SECONDS = 900.0  # 15 minutes
DEFAULT_MAX_DAILY_QUOTA_COOLDOWN_SECONDS = 21600.0  # 6 hours

_UNSET: Any = object()


class ModelRouter(BaseConversationModel):
    """Long-lived hybrid router with Gemini primary and local Ollama fallback."""

    def __init__(
        self,
        primary: Optional[BaseConversationModel] = None,
        fallback: Any = _UNSET,
        *,
        fallback_enabled: Optional[bool] = None,
        base_cooldown_seconds: Optional[float] = None,
        max_transient_cooldown_seconds: float = DEFAULT_MAX_TRANSIENT_COOLDOWN_SECONDS,
        daily_quota_cooldown_seconds: Optional[float] = None,
        fallback_timeout_seconds: Optional[float] = None,
    ):
        self.primary: BaseConversationModel = primary if primary is not None else GeminiModelAdapter()
        self.fallback: Optional[OllamaModelAdapter] = OllamaModelAdapter() if fallback is _UNSET else fallback

        self._fallback_enabled_override: Optional[bool] = fallback_enabled
        self._fallback_timeout_override: Optional[float] = (
            max(1.0, float(fallback_timeout_seconds)) if fallback_timeout_seconds is not None else None
        )
        base_cd = (
            float(base_cooldown_seconds)
            if base_cooldown_seconds is not None
            else float(Settings.GEMINI_COOLDOWN_SECONDS)
        )
        self.base_cooldown_seconds: float = max(1.0, base_cd)
        self.max_transient_cooldown_seconds: float = max(
            self.base_cooldown_seconds,
            float(max_transient_cooldown_seconds),
        )
        if daily_quota_cooldown_seconds is not None:
            self.daily_quota_cooldown_seconds: float = max(
                self.base_cooldown_seconds,
                float(daily_quota_cooldown_seconds),
            )
        else:
            self.daily_quota_cooldown_seconds = min(
                max(self.base_cooldown_seconds * 30.0, 3600.0),
                DEFAULT_MAX_DAILY_QUOTA_COOLDOWN_SECONDS,
            )

        self._lock = threading.Lock()
        self._gemini_cooldown_until: float = 0.0
        self._consecutive_transient_failures: int = 0
        self._last_provider_used: Optional[str] = None
        self._last_fallback_reason: Optional[str] = None
        self._last_failure_classification: Optional[str] = None
        self._last_cooldown_reason: Optional[str] = None

    # ------------------------------------------------------------------
    # BaseConversationModel identity properties
    # ------------------------------------------------------------------

    @property
    def provider_name(self) -> str:
        return "Hybrid Router (Gemini -> Ollama)"

    @property
    def model_name(self) -> str:
        with self._lock:
            last = self._last_provider_used
        if last == "ollama" and self.fallback is not None:
            return self.fallback.model_name
        return self.primary.model_name

    def is_configured(self) -> bool:
        if self.primary.is_configured():
            return True
        return bool(
            self._is_fallback_enabled()
            and self.fallback is not None
            and self.fallback.is_configured()
        )

    # ------------------------------------------------------------------
    # Thread-safe state helpers
    # ------------------------------------------------------------------

    def _is_fallback_enabled(self) -> bool:
        if self._fallback_enabled_override is not None:
            return bool(self._fallback_enabled_override)
        return bool(Settings.LLM_FALLBACK_ENABLED)

    def _get_fallback_timeout(self, override: Optional[float] = None) -> float:
        """Returns the independent bounded timeout for Ollama fallback turns."""
        if override is not None:
            return max(1.0, float(override))
        if self._fallback_timeout_override is not None:
            return self._fallback_timeout_override
        return float(Settings.OLLAMA_TIMEOUT_SECONDS)

    def _is_gemini_in_cooldown(self, now: float) -> Tuple[bool, float]:
        with self._lock:
            remaining = self._gemini_cooldown_until - now
            if remaining > 0.0:
                return True, remaining
            return False, 0.0

    def _record_gemini_success(self) -> None:
        with self._lock:
            self._gemini_cooldown_until = 0.0
            self._consecutive_transient_failures = 0
            self._last_cooldown_reason = None
            self._last_fallback_reason = None
            self._last_provider_used = "gemini"

    def _record_gemini_failure(self, reason: str, *, apply_cooldown: bool) -> float:
        safe_reason = str(reason or "unknown")
        with self._lock:
            self._last_failure_classification = f"gemini:{safe_reason}"
            if not apply_cooldown:
                return 0.0

            if safe_reason == "daily_quota":
                cooldown = self.daily_quota_cooldown_seconds
            else:
                self._consecutive_transient_failures += 1
                exp = min(self._consecutive_transient_failures - 1, 16)
                cooldown = min(
                    self.base_cooldown_seconds * (2 ** exp),
                    self.max_transient_cooldown_seconds,
                )

            now = time.monotonic()
            self._gemini_cooldown_until = now + cooldown
            self._last_cooldown_reason = safe_reason
            self._last_fallback_reason = safe_reason
            return cooldown

    def _record_ollama_success(self, fallback_reason: str) -> None:
        with self._lock:
            self._last_provider_used = "ollama"
            self._last_fallback_reason = str(fallback_reason)

    def _record_ollama_failure(self, reason: str) -> None:
        safe_reason = str(reason or "unknown")
        with self._lock:
            self._last_failure_classification = f"ollama:{safe_reason}"

    @staticmethod
    def _emit_diag(event_type: str, detail: str) -> None:
        """Records provider-routing metadata only (never secrets, prompts, or transcripts)."""
        try:
            DiagnosticTracker.get_instance().record_event(event_type, detail=detail)
        except Exception:
            pass

    @staticmethod
    def _format_synthesis_fallback_message(executed_results: List[Any]) -> str:
        """Builds a truthful reply when a tool already ran but synthesis failed."""
        last_summary = ""
        if executed_results:
            last_summary = str(getattr(executed_results[-1], "spoken_summary", "") or "").strip()
        if last_summary:
            return f"{last_summary} (I couldn't reach my backup model for a fuller reply, sir.)"
        return (
            "I finished running the action, sir, but I couldn't reach Gemini or "
            "my local backup model to summarize the result."
        )

    # ------------------------------------------------------------------
    # Public status & lifecycle
    # ------------------------------------------------------------------

    def get_status(self) -> Dict[str, Any]:
        """
        Returns safe, sanitized router status.
        GUARANTEE: Never exposes API keys, credentials, prompts, or conversation contents.
        """
        now = time.monotonic()
        with self._lock:
            remaining = max(0.0, self._gemini_cooldown_until - now)
            in_cooldown = remaining > 0.0
            last_provider = self._last_provider_used
            last_reason = self._last_fallback_reason

        return {
            "primary_provider": "gemini",
            "last_provider_used": last_provider,
            "fallback_enabled": self._is_fallback_enabled(),
            "gemini_in_cooldown": in_cooldown,
            "gemini_cooldown_remaining_seconds": round(remaining, 1),
            "last_fallback_reason": last_reason,
            "ollama_configured": bool(self.fallback is not None and self.fallback.is_configured()),
        }

    async def aclose(self) -> None:
        """Cleanly closes owned async resources (e.g., Ollama httpx client)."""
        if self.fallback is not None and hasattr(self.fallback, "aclose"):
            await self.fallback.aclose()

    # ------------------------------------------------------------------
    # Routing: run_with_tools
    # ------------------------------------------------------------------

    async def run_with_tools(
        self,
        messages: List[Dict[str, str]],
        system_instruction: str,
        registry: Any,
        cancel_token: Optional[CancellationToken] = None,
        max_tool_calls: int = 3,
        timeout_seconds: float = 30.0,
        *,
        fallback_timeout_seconds: Optional[float] = None,
    ) -> Tuple[str, List[Any]]:
        """
        Executes a conversation/tool-calling turn across Gemini (primary) and Ollama (fallback).
        Guarantees zero duplicate tool execution if Gemini fails mid-turn after executing tools.
        """
        # Cancellation check #1: before selecting any provider
        if cancel_token and cancel_token.is_cancelled:
            return "", []

        deadline = time.monotonic() + max(1.0, float(timeout_seconds))
        primary_configured = self.primary.is_configured()
        in_cooldown, _remaining_cd = self._is_gemini_in_cooldown(time.monotonic())

        preserved_results: List[Any] = []
        fallback_reason: Optional[str] = None

        # 1. Try primary (Gemini) when configured and not in cooldown
        if primary_configured and not in_cooldown:
            remaining = max(1.0, deadline - time.monotonic())
            try:
                text, results = await self.primary.run_with_tools(
                    messages,
                    system_instruction,
                    registry,
                    cancel_token=cancel_token,
                    max_tool_calls=max_tool_calls,
                    timeout_seconds=remaining,
                )
                if cancel_token and cancel_token.is_cancelled:
                    return "", list(results)
                self._record_gemini_success()
                self._emit_diag("MODEL_ROUTE", "provider=gemini")
                return text, results
            except asyncio.CancelledError:
                raise
            except ProviderFailureError as err:
                if cancel_token and cancel_token.is_cancelled:
                    return "", list(err.executed_results)
                if not err.fallback_eligible:
                    self._record_gemini_failure(err.reason, apply_cooldown=False)
                    self._emit_diag("MODEL_ERROR", f"provider=gemini reason={err.reason} fallback=false")
                    raise
                cooldown = self._record_gemini_failure(err.reason, apply_cooldown=True)
                preserved_results = list(err.executed_results)
                fallback_reason = err.reason
                self._emit_diag(
                    "MODEL_FALLBACK",
                    f"from=gemini reason={err.reason} cooldown_s={round(cooldown, 1)} prior_tools={len(preserved_results)}",
                )
            except Exception:
                # Unknown errors fail closed: never silently fallback
                self._record_gemini_failure("unknown", apply_cooldown=False)
                self._emit_diag("MODEL_ERROR", "provider=gemini reason=unknown fallback=false")
                raise
        elif in_cooldown:
            fallback_reason = "gemini_cooldown"
            self._emit_diag("MODEL_FALLBACK", "from=gemini reason=gemini_cooldown")
        else:
            fallback_reason = "gemini_unconfigured"

        # Cancellation check #2: before starting fallback
        if cancel_token and cancel_token.is_cancelled:
            return "", preserved_results

        # 2. Try local Ollama fallback if enabled & configured
        if self._is_fallback_enabled() and self.fallback is not None and self.fallback.is_configured():
            # Give Ollama its own independent bounded deadline instead of Gemini's depleted time
            ollama_timeout = self._get_fallback_timeout(fallback_timeout_seconds)

            try:
                if preserved_results:
                    # CASE B: At least one tool already executed.
                    # STRICTLY synthesis-only: NO tools exported, NO tools executed.
                    text, results = await self.fallback.run_with_tools(
                        messages,
                        system_instruction,
                        registry,
                        cancel_token=cancel_token,
                        max_tool_calls=0,
                        timeout_seconds=ollama_timeout,
                        allow_tools=False,
                        existing_results=preserved_results,
                    )
                else:
                    # CASE A: No tool has executed yet.
                    # Ollama may use the shared ToolRegistry with the caller's budget.
                    text, results = await self.fallback.run_with_tools(
                        messages,
                        system_instruction,
                        registry,
                        cancel_token=cancel_token,
                        max_tool_calls=max_tool_calls,
                        timeout_seconds=ollama_timeout,
                        allow_tools=True,
                        existing_results=None,
                    )

                if cancel_token and cancel_token.is_cancelled:
                    return "", list(results) if results else preserved_results

                self._record_ollama_success(fallback_reason or "fallback")
                self._emit_diag(
                    "MODEL_ROUTE",
                    f"provider=ollama reason={fallback_reason or 'fallback'} synthesis_only={bool(preserved_results)}",
                )
                return text, results
            except asyncio.CancelledError:
                raise
            except ProviderFailureError as ol_err:
                if cancel_token and cancel_token.is_cancelled:
                    return "", preserved_results
                self._record_ollama_failure(ol_err.reason)
                self._emit_diag(
                    "MODEL_FALLBACK_FAILED",
                    f"provider=ollama reason={ol_err.reason} synthesis_only={bool(preserved_results)}",
                )
                if preserved_results:
                    return self._format_synthesis_fallback_message(preserved_results), preserved_results
                return UNAVAILABLE_MESSAGE, []

        # 3. Both providers unavailable (or fallback disabled / unconfigured)
        if preserved_results:
            return self._format_synthesis_fallback_message(preserved_results), preserved_results
        return UNAVAILABLE_MESSAGE, []

    # ------------------------------------------------------------------
    # Routing: stream_response (BaseConversationModel compatibility)
    # ------------------------------------------------------------------

    async def stream_response(
        self,
        messages: List[Dict[str, str]],
        system_instruction: str,
        cancel_token: Optional[CancellationToken] = None,
    ) -> AsyncGenerator[str, None]:
        if cancel_token and cancel_token.is_cancelled:
            return

        primary_configured = self.primary.is_configured()
        in_cooldown, _ = self._is_gemini_in_cooldown(time.monotonic())
        emitted_any = False
        fallback_reason: Optional[str] = None

        if primary_configured and not in_cooldown:
            try:
                async for token in self.primary.stream_response(messages, system_instruction, cancel_token):
                    if cancel_token and cancel_token.is_cancelled:
                        return
                    emitted_any = True
                    yield token
                self._record_gemini_success()
                return
            except asyncio.CancelledError:
                raise
            except ProviderFailureError as err:
                if cancel_token and cancel_token.is_cancelled:
                    return
                if not err.fallback_eligible or emitted_any:
                    self._record_gemini_failure(err.reason, apply_cooldown=err.fallback_eligible)
                    raise
                self._record_gemini_failure(err.reason, apply_cooldown=True)
                fallback_reason = err.reason
        elif in_cooldown:
            fallback_reason = "gemini_cooldown"
        else:
            fallback_reason = "gemini_unconfigured"

        if cancel_token and cancel_token.is_cancelled:
            return

        if self._is_fallback_enabled() and self.fallback is not None and self.fallback.is_configured():
            try:
                async for token in self.fallback.stream_response(messages, system_instruction, cancel_token):
                    if cancel_token and cancel_token.is_cancelled:
                        return
                    yield token
                self._record_ollama_success(fallback_reason or "fallback")
                return
            except asyncio.CancelledError:
                raise
            except ProviderFailureError as ol_err:
                self._record_ollama_failure(ol_err.reason)
                yield UNAVAILABLE_MESSAGE
                return

        yield UNAVAILABLE_MESSAGE
