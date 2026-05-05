"""
Claude API client with retry mechanism and token tracking.

Supports:
    - Multi-model: Sonnet (creative writing) / Haiku (summaries)
    - Exponential backoff retry on rate limits & transient errors
    - Token usage tracking for budget management
    - Configurable temperature, max_tokens, and timeout
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import anthropic
from anthropic import (
    APIError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)
from loguru import logger

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class TokenUsage:
    """Tracks token consumption for a single API call.

    Pricing can be configured via input_price_per_mtok / output_price_per_mtok.
    Defaults are Claude Sonnet pricing ($3/$15 per million tokens).
    For DeepSeek, use ~$0.14 / $0.28.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    input_price_per_mtok: float = 3.0
    output_price_per_mtok: float = 15.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def total_cost_usd(self) -> float:
        """Estimated USD cost using configured per-token pricing."""
        input_cost = (self.input_tokens / 1_000_000) * self.input_price_per_mtok
        output_cost = (self.output_tokens / 1_000_000) * self.output_price_per_mtok
        return round(input_cost + output_cost, 6)


@dataclass
class GenerationResult:
    """Result of a single generation call."""

    text: str
    model: str
    usage: TokenUsage
    stop_reason: str = ""
    latency_ms: float = 0.0


# ---------------------------------------------------------------------------
# Retry configuration
# ---------------------------------------------------------------------------

RETRYABLE_ERRORS = (
    RateLimitError,
    APITimeoutError,
    InternalServerError,
)

_MAX_RETRIES = 5
_BASE_DELAY_SECONDS = 2.0
_MAX_DELAY_SECONDS = 60.0


def _should_retry(error: Exception) -> bool:
    """Whether an error is transient and worth retrying."""
    if isinstance(error, RETRYABLE_ERRORS):
        return True
    # Also retry on generic API errors that might be transient
    if isinstance(error, APIError):
        return True
    return False


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class ClaudeClient:
    """Wrapper around the Anthropic Claude API.

    Usage::

        client = ClaudeClient(api_key="...")
        result = client.generate(
            prompt="Write a chapter opening...",
            system_prompt="You are a novel writer.",
            model="claude-sonnet-4-20250514",
        )
        print(result.text)
    """

    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        default_model: str = "claude-sonnet-4-20250514",
        summary_model: str = "claude-haiku-4-20250514",
        max_retries: int = _MAX_RETRIES,
        base_delay_seconds: float = _BASE_DELAY_SECONDS,
        max_delay_seconds: float = _MAX_DELAY_SECONDS,
        timeout_seconds: float = 120.0,
        default_max_tokens: int = 4096,
        default_temperature: float = 0.7,
        input_price_per_mtok: float = 3.0,
        output_price_per_mtok: float = 15.0,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.default_model = default_model
        self.summary_model = summary_model
        self.max_retries = max_retries
        self.base_delay_seconds = base_delay_seconds
        self.max_delay_seconds = max_delay_seconds
        self.timeout_seconds = timeout_seconds
        self.default_max_tokens = default_max_tokens
        self.default_temperature = default_temperature
        self.input_price_per_mtok = input_price_per_mtok
        self.output_price_per_mtok = output_price_per_mtok

        # Build the underlying client
        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": timeout_seconds,
            "max_retries": 0,  # We handle retries ourselves
        }
        if base_url:
            client_kwargs["base_url"] = base_url
        if extra_headers:
            client_kwargs["default_headers"] = extra_headers
        self._client = anthropic.Anthropic(**client_kwargs)

        # Cumulative tracking (across calls in a session)
        self.total_usage = TokenUsage(
            input_price_per_mtok=input_price_per_mtok,
            output_price_per_mtok=output_price_per_mtok,
        )
        self.total_calls = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop_sequences: list[str] | None = None,
    ) -> GenerationResult:
        """Generate text with Claude.

        Args:
            prompt: User message content.
            system_prompt: System-level instruction.
            model: Model name (defaults to self.default_model).
            temperature: Sampling temperature (0.0-1.0).
            max_tokens: Max tokens to generate.
            stop_sequences: Optional stop sequences.

        Returns:
            GenerationResult with text, usage, and metadata.
        """
        model = model or self.default_model
        temperature = temperature if temperature is not None else self.default_temperature
        max_tokens = max_tokens or self.default_max_tokens

        messages = [{"role": "user", "content": prompt}]
        if stop_sequences is None:
            stop_sequences = []

        t0 = time.perf_counter()
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.messages.create(
                    model=model,
                    system=system_prompt if system_prompt else anthropic.NOT_GIVEN,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stop_sequences=stop_sequences,
                    extra_body={"thinking": {"type": "disabled"}},
                )
                latency_ms = (time.perf_counter() - t0) * 1000

                # Extract text from content blocks.
                # Only "text" blocks are used for output. "thinking"
                # blocks (DeepSeek V4 reasoning) are logged but NOT
                # mixed into the output text — doing so would break
                # JSON extraction downstream.
                text = ""
                thinking_text = ""
                for block in response.content:
                    block_type = getattr(block, "type", "?")
                    if block_type == "text":
                        text += block.text
                    elif block_type == "thinking":
                        thinking_text = getattr(block, "thinking", "") or ""
                        logger.debug(
                            "Thinking block (%d chars) — kept separate, not in output.",
                            len(thinking_text),
                        )
                    else:
                        # Fallback: try common attributes
                        for attr in ("text", "thinking", "content", "data"):
                            val = getattr(block, attr, None)
                            if val and isinstance(val, str):
                                logger.debug(
                                    "Block type='{t}' → used .{attr}",
                                    t=block_type,
                                    attr=attr,
                                )
                                text += val
                                break
                        else:
                            logger.warning(
                                "Unknown block type='{t}' — cannot extract text. "
                                "Block attrs: {attrs}",
                                t=block_type,
                                attrs=[a for a in dir(block) if not a.startswith("_")],
                            )

                # Extract usage
                # If no text blocks found but thinking exists, fall back to thinking
                if not text.strip() and thinking_text:
                    logger.warning(
                        "No text blocks in response; falling back to thinking "
                        "block (%d chars). This may break JSON extraction.",
                        len(thinking_text),
                    )
                    text = thinking_text

                usage = TokenUsage(
                    input_tokens=response.usage.input_tokens or 0,
                    output_tokens=response.usage.output_tokens or 0,
                    cache_read_input_tokens=getattr(
                        response.usage, "cache_read_input_tokens", 0
                    ) or 0,
                    cache_creation_input_tokens=getattr(
                        response.usage, "cache_creation_input_tokens", 0
                    ) or 0,
                    input_price_per_mtok=self.input_price_per_mtok,
                    output_price_per_mtok=self.output_price_per_mtok,
                )

                # Update cumulative tracking
                self.total_usage.input_tokens += usage.input_tokens
                self.total_usage.output_tokens += usage.output_tokens
                self.total_calls += 1

                logger.info(
                    "API call #{call} | model={model} | "
                    "in={in_tok} out={out_tok} total={total} | "
                    "latency={lat:.0f}ms | cost=${cost:.4f}",
                    call=self.total_calls,
                    model=model,
                    in_tok=usage.input_tokens,
                    out_tok=usage.output_tokens,
                    total=usage.total_tokens,
                    lat=latency_ms,
                    cost=usage.total_cost_usd,
                )

                return GenerationResult(
                    text=text,
                    model=model,
                    usage=usage,
                    stop_reason=response.stop_reason or "",
                    latency_ms=latency_ms,
                )

            except Exception as exc:
                last_exc = exc

                if not _should_retry(exc) or attempt >= self.max_retries:
                    logger.error(
                        "API call failed (attempt {attempt}/{max}): {err}",
                        attempt=attempt + 1,
                        max=self.max_retries + 1,
                        err=exc,
                    )
                    raise

                delay = min(
                    self.base_delay_seconds * (2**attempt),
                    self.max_delay_seconds,
                )
                logger.warning(
                    "API transient error (attempt {attempt}/{max}): {err} | "
                    "retrying in {delay:.1f}s...",
                    attempt=attempt + 1,
                    max=self.max_retries + 1,
                    err=exc,
                    delay=delay,
                )
                time.sleep(delay)

        # Should never reach here
        raise last_exc  # type: ignore[misc]

    def generate_chapter(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> GenerationResult:
        """Generate a full chapter (higher max_tokens default)."""
        return self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens or 8192,
        )

    def generate_summary(
        self,
        content: str,
        *,
        instruction: str = "Summarize the following text concisely:",
        model: str | None = None,
    ) -> GenerationResult:
        """Generate a summary (uses Haiku by default for cost savings)."""
        return self.generate(
            prompt=f"{instruction}\n\n{content}",
            system_prompt="You are a precise summarizer. Be concise and accurate.",
            model=model or self.summary_model,
            temperature=0.3,  # Lower temperature for factual summaries
            max_tokens=1024,
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        system_prompt: str = "",
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> GenerationResult:
        """Multi-turn chat (for iterative refinement).

        Args:
            messages: List of {"role": "...", "content": "..."} dicts.
            system_prompt: System-level instruction.
            model: Model override.
            temperature: Sampling temperature.
            max_tokens: Max tokens to generate.
        """
        model = model or self.default_model
        temperature = temperature if temperature is not None else self.default_temperature
        max_tokens = max_tokens or self.default_max_tokens

        t0 = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.messages.create(
                    model=model,
                    system=system_prompt if system_prompt else anthropic.NOT_GIVEN,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=temperature,
                    max_tokens=max_tokens,
                    extra_body={"thinking": {"type": "disabled"}},
                )
                latency_ms = (time.perf_counter() - t0) * 1000

                text = ""
                thinking_text = ""
                for block in response.content:
                    block_type = getattr(block, "type", "?")
                    if block_type == "text":
                        text += block.text
                    elif block_type == "thinking":
                        thinking_text = getattr(block, "thinking", "") or ""
                        logger.debug(
                            "Chat thinking block (%d chars) — kept separate.",
                            len(thinking_text),
                        )
                    else:
                        for attr in ("text", "thinking", "content", "data"):
                            val = getattr(block, attr, None)
                            if val and isinstance(val, str):
                                text += val
                                break
                        else:
                            logger.warning(
                                "Chat: unknown block type='{t}' — attrs: {attrs}",
                                t=block_type,
                                attrs=[a for a in dir(block) if not a.startswith("_")],
                            )

                usage = TokenUsage(
                    input_tokens=response.usage.input_tokens or 0,
                    output_tokens=response.usage.output_tokens or 0,
                    cache_read_input_tokens=getattr(
                        response.usage, "cache_read_input_tokens", 0
                    ) or 0,
                    cache_creation_input_tokens=getattr(
                        response.usage, "cache_creation_input_tokens", 0
                    ) or 0,
                    input_price_per_mtok=self.input_price_per_mtok,
                    output_price_per_mtok=self.output_price_per_mtok,
                )

                self.total_usage.input_tokens += usage.input_tokens
                self.total_usage.output_tokens += usage.output_tokens
                self.total_calls += 1

                logger.info(
                    "Chat call #{call} | model={model} | "
                    "in={in_tok} out={out_tok} | cost=${cost:.4f}",
                    call=self.total_calls,
                    model=model,
                    in_tok=usage.input_tokens,
                    out_tok=usage.output_tokens,
                    cost=usage.total_cost_usd,
                )

                return GenerationResult(
                    text=text,
                    model=model,
                    usage=usage,
                    stop_reason=response.stop_reason or "",
                    latency_ms=latency_ms,
                )

            except Exception as exc:
                if not _should_retry(exc) or attempt >= self.max_retries:
                    logger.error("Chat call failed: " + str(exc))
                    raise
                delay = min(
                    self.base_delay_seconds * (2**attempt),
                    self.max_delay_seconds,
                )
                logger.warning(f"Chat retry in {delay:.1f}s...")
                time.sleep(delay)

        raise RuntimeError("Unreachable")

    # ------------------------------------------------------------------
    # Session stats
    # ------------------------------------------------------------------

    def reset_usage(self) -> None:
        """Reset cumulative token tracking."""
        self.total_usage = TokenUsage()
        self.total_calls = 0

    @property
    def session_cost_usd(self) -> float:
        return self.total_usage.total_cost_usd

    def __repr__(self) -> str:
        return (
            f"ClaudeClient(model={self.default_model}, "
            f"calls={self.total_calls}, "
            f"total_tokens={self.total_usage.total_tokens}, "
            f"cost=${self.session_cost_usd:.4f})"
        )
