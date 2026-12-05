import json
import time
from typing import AsyncGenerator, Optional

import httpx

from .base import (
    ChatResponse,
    LLMProvider,
    ProviderError,
    build_messages,
    derived_metrics,
    read_stream_error,
    strip_think,
    try_read_body,
)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_CHAT_URL = f"{OPENROUTER_BASE_URL}/chat/completions"
OPENROUTER_MODELS_URL = f"{OPENROUTER_BASE_URL}/models"
DEFAULT_TIMEOUT = 180.0
# Self-hosted OpenAI-compatible servers (llama-server, vLLM) run big local
# models — give them the same generous budget as the Ollama provider.
OPENAI_COMPAT_TIMEOUT = 21600.0
MODELS_TIMEOUT = 30.0


class OpenRouterProvider(LLMProvider):
    """Provider for OpenRouter's unified API — or, with a custom base_url,
    any OpenAI-compatible /v1 endpoint (llama-server, vLLM, ...)."""

    def __init__(
        self,
        api_key: str,
        client: httpx.AsyncClient,
        base_url: str = OPENROUTER_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
    ):
        self.api_key = api_key
        self._client = client
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _chat_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def _models_url(self) -> str:
        return f"{self.base_url}/models"

    def _headers(self) -> dict:
        headers = {
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/fusion-app",
            "X-Title": "Fusion App",
        }
        # Self-hosted endpoints commonly run without auth.
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _to_wire_message(msg: dict) -> dict:
        """Translate one normalized message to OpenAI wire format:
        tool results keep tool_call_id; assistant tool_calls carry
        `arguments` as a JSON string."""
        if msg.get("role") == "tool":
            return {
                "role": "tool",
                "tool_call_id": msg.get("tool_call_id") or "",
                "content": msg.get("content", ""),
            }
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            return {
                "role": "assistant",
                "content": msg.get("content") or None,
                "tool_calls": [
                    {
                        "id": tc.get("id") or f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": tc.get("name", ""),
                            "arguments": json.dumps(tc.get("arguments") or {}),
                        },
                    }
                    for i, tc in enumerate(msg["tool_calls"])
                ],
            }
        return msg

    @staticmethod
    def _parse_tool_calls(message: dict) -> Optional[list]:
        """Normalize OpenAI-style tool_calls: `arguments` is a JSON string;
        malformed JSON yields arguments=None (per-call ERROR downstream,
        never a crash)."""
        raw = message.get("tool_calls")
        if not raw:
            return None
        calls = []
        for i, tc in enumerate(raw):
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = None
            if not isinstance(args, dict):
                args = None
            calls.append(
                {"id": tc.get("id") or f"call_{i}", "name": fn.get("name", ""), "arguments": args}
            )
        return calls

    def _body(
        self,
        messages: list[dict],
        model: str,
        stream: bool,
        tools: Optional[list[dict]] = None,
        **kwargs,
    ) -> dict:
        msgs = build_messages(messages, kwargs.get("system_prompt"))
        body = {
            "model": model,
            "messages": [self._to_wire_message(m) for m in msgs],
            "stream": stream,
        }
        if tools:
            body["tools"] = tools
            if kwargs.get("tool_choice") is not None:
                body["tool_choice"] = kwargs["tool_choice"]
        if kwargs.get("max_tokens"):
            body["max_tokens"] = kwargs["max_tokens"]
        return body

    async def chat(
        self,
        messages: list[dict],
        model: str,
        tools: Optional[list[dict]] = None,
        **kwargs,
    ) -> ChatResponse:
        if not self.api_key and self.base_url == OPENROUTER_BASE_URL:
            return ChatResponse(
                content="", model=model, error="OpenRouter API key not set"
            )

        start = time.monotonic()
        try:
            resp = await self._client.post(
                self._chat_url(),
                headers=self._headers(),
                json=self._body(messages, model, stream=False, tools=tools, **kwargs),
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            elapsed = (time.monotonic() - start) * 1000

            message = data["choices"][0]["message"]
            # content is null when the model returns tool_calls
            content = strip_think(message.get("content") or "")
            usage = data.get("usage")
            return ChatResponse(
                content=content,
                model=model,
                latency_ms=elapsed,
                usage=usage,
                tool_calls=self._parse_tool_calls(message),
                metrics=derived_metrics(usage, elapsed),
            )
        except httpx.HTTPStatusError as e:
            detail = await try_read_body(e.response)
            elapsed = (time.monotonic() - start) * 1000
            return ChatResponse(
                content="",
                model=model,
                latency_ms=elapsed,
                error=f"HTTP {e.response.status_code}: {detail}",
            )
        except Exception as e:
            elapsed = (time.monotonic() - start) * 1000
            return ChatResponse(
                content="", model=model, latency_ms=elapsed, error=str(e)
            )

    async def chat_stream(
        self,
        messages: list[dict],
        model: str,
        emit_metrics: bool = False,
        emit_thinking: bool = False,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        """Yield plain-text content deltas. Raises ProviderError on failure.

        With emit_metrics=True, usage is requested on the stream
        (stream_options.include_usage) and yielded as a trailing
        {"metrics": {...}} dict; tok/s is derived from wall time.
        With emit_thinking=True, reasoning deltas are yielded as
        {"thinking": "..."} dicts.
        """
        if not self.api_key and self.base_url == OPENROUTER_BASE_URL:
            raise ProviderError("OpenRouter API key not set")

        body = self._body(messages, model, stream=True, **kwargs)
        if emit_metrics:
            body["stream_options"] = {"include_usage": True}
        start = time.monotonic()
        usage = None
        async with self._client.stream(
            "POST",
            self._chat_url(),
            headers=self._headers(),
            json=body,
            timeout=self.timeout,
        ) as resp:
            if resp.status_code >= 400:
                detail = await read_stream_error(resp)
                raise ProviderError(f"HTTP {resp.status_code}: {detail}")
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                payload = line[6:].strip()
                if payload == "[DONE]":
                    break
                try:
                    data = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if data.get("usage"):
                    usage = data["usage"]
                choices = data.get("choices") or []
                if not choices:
                    continue
                delta_obj = choices[0].get("delta") or {}
                if emit_thinking:
                    # llama-server/vLLM/DeepSeek use reasoning_content,
                    # OpenRouter uses reasoning; some servers send both with
                    # the same text, so take one, never both.
                    reasoning = delta_obj.get("reasoning_content") or delta_obj.get("reasoning")
                    if reasoning:
                        yield {"thinking": reasoning}
                delta = delta_obj.get("content")
                if delta:
                    yield delta
        if emit_metrics:
            metrics = derived_metrics(usage, (time.monotonic() - start) * 1000)
            if metrics:
                yield {"metrics": metrics}

    async def list_models(self) -> list[dict]:
        if not self.api_key and self.base_url == OPENROUTER_BASE_URL:
            return []
        try:
            resp = await self._client.get(
                self._models_url(), headers=self._headers(), timeout=MODELS_TIMEOUT
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("data", [])
        except Exception:
            return []
