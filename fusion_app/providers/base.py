import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncGenerator, Optional

import httpx


class ProviderError(Exception):
    """Raised when an upstream provider request fails (bad status, bad key, unreachable)."""


@dataclass
class ChatResponse:
    """Unified response from any LLM provider."""
    content: str
    model: str
    latency_ms: float = 0.0
    usage: Optional[dict] = None
    error: Optional[str] = None
    # Normalized tool calls regardless of provider:
    # [{"id": str|None, "name": str, "arguments": dict|None}]
    # arguments is None when the provider returned unparseable JSON.
    tool_calls: Optional[list] = None
    # Non-fatal notice (e.g. "model does not support tools; ran without").
    warning: Optional[str] = None
    # Tool-loop trace attached by PanelManager when this response was
    # produced through _chat_with_tools.
    tool_trace: Optional[list] = None
    # Performance metrics — only keys the backend actually reported or that
    # were directly measured; never estimated values presented as real.
    # {ttft_ms?, tokens_in?, tokens_out?, tok_per_sec?, prompt_tok_per_sec?,
    #  source: "runtime"|"derived"}
    metrics: Optional[dict] = None


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_THINK_LEADING = re.compile(r"\A.*?</think>", re.DOTALL)


def strip_think(text: str) -> str:
    """Remove inline reasoning from a model response.

    Strips <think>...</think> blocks, plus a leading block that ends with
    </think> without an opening tag (some models, e.g. ornith 1.5, emit
    reasoning that way).
    """
    if "</think>" not in text:
        return text
    cleaned = _THINK_BLOCK.sub("", text)
    cleaned = _THINK_LEADING.sub("", cleaned, count=1) if "</think>" in cleaned else cleaned
    return cleaned.lstrip()


def ollama_metrics(data: dict) -> Optional[dict]:
    """Token metrics from an Ollama final response/chunk (durations in ns).

    source="runtime": these are the runtime's own numbers, not derived from
    wall-clock time.
    """
    eval_count = data.get("eval_count")
    eval_duration = data.get("eval_duration")
    prompt_count = data.get("prompt_eval_count")
    prompt_duration = data.get("prompt_eval_duration")
    m: dict = {}
    if prompt_count is not None:
        m["tokens_in"] = prompt_count
    if eval_count is not None:
        m["tokens_out"] = eval_count
    if eval_count and eval_duration:
        m["tok_per_sec"] = round(eval_count / (eval_duration / 1e9), 1)
    if prompt_count and prompt_duration:
        m["prompt_tok_per_sec"] = round(prompt_count / (prompt_duration / 1e9), 1)
    if not m:
        return None
    m["source"] = "runtime"
    return m


def derived_metrics(usage: Optional[dict], gen_ms: float) -> Optional[dict]:
    """Token metrics from an OpenAI-style usage dict plus measured wall time.

    source="derived": tok/s divides completion tokens by total request time
    (network included), so it understates the model's raw speed slightly.
    """
    if not usage:
        return None
    m: dict = {}
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    if prompt_tokens is not None:
        m["tokens_in"] = prompt_tokens
    if completion_tokens is not None:
        m["tokens_out"] = completion_tokens
    if completion_tokens and gen_ms > 0:
        m["tok_per_sec"] = round(completion_tokens / (gen_ms / 1000), 1)
    if not m:
        return None
    m["source"] = "derived"
    return m


def build_messages(messages: list[dict], system_prompt: Optional[str] = None) -> list[dict]:
    """Prepend an optional system prompt to a copy of the message list."""
    msgs = list(messages)
    if system_prompt:
        msgs.insert(0, {"role": "system", "content": system_prompt})
    return msgs


async def try_read_body(response: httpx.Response) -> str:
    """Extract a short error detail from an already-read response."""
    try:
        body = response.json()
        return json.dumps(body, indent=2)[:500]
    except Exception:
        return response.text[:500]


async def read_stream_error(response: httpx.Response) -> str:
    """Read a short error detail from a streaming response body."""
    raw = await response.aread()
    return raw[:500].decode(errors="replace")


class LLMProvider(ABC):
    """Abstract base for all LLM providers (OpenRouter, Ollama, etc.)."""

    @abstractmethod
    async def chat(
        self,
        messages: list[dict],
        model: str,
        tools: Optional[list[dict]] = None,
        **kwargs,
    ) -> ChatResponse:
        """Send messages to a model and return the full response.

        `tools` is an OpenAI-style specs array. Messages may contain
        normalized assistant tool_calls / role:"tool" entries (see
        ChatResponse.tool_calls); each provider translates them to its
        native wire format. chat_stream() never takes tools — the tool
        loop is non-streaming by design.
        """
        ...

    @abstractmethod
    def chat_stream(
        self,
        messages: list[dict],
        model: str,
        emit_metrics: bool = False,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        """Send messages and yield plain-text content deltas as they arrive.

        With emit_metrics=True, a final {"metrics": {...}} dict may be
        yielded after the last text delta (consumers must isinstance-guard).
        Raises ProviderError (or an httpx error) on failure — never yields
        error payloads as content.
        """
        ...

    @abstractmethod
    async def list_models(self) -> list[dict]:
        """Return available models from this provider."""
        ...
