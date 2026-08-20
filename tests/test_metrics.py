"""Tests for performance metrics (TTFT, tokens/sec) capture and surfacing."""
import json

import httpx
import pytest
import respx
from httpx import AsyncClient

from fusion_app.config import SlotConfig
from fusion_app.providers.base import derived_metrics, ollama_metrics
from fusion_app.providers.ollama import OllamaProvider
from fusion_app.providers.openrouter import OPENROUTER_CHAT_URL, OpenRouterProvider

from .test_streaming import OLLAMA_CHAT_URL, configure, five_slots, parse_sse


@pytest.fixture
async def http_client():
    async with httpx.AsyncClient() as c:
        yield c


# ── Unit: metric math ────────────────────────────────────────────────────────


def test_ollama_metrics_full():
    m = ollama_metrics(
        {
            "eval_count": 100,
            "eval_duration": 2_000_000_000,  # 2s in ns
            "prompt_eval_count": 50,
            "prompt_eval_duration": 500_000_000,  # 0.5s
        }
    )
    assert m == {
        "tokens_in": 50,
        "tokens_out": 100,
        "tok_per_sec": 50.0,
        "prompt_tok_per_sec": 100.0,
        "source": "runtime",
    }


def test_ollama_metrics_partial_and_empty():
    assert ollama_metrics({}) is None
    m = ollama_metrics({"eval_count": 7})
    assert m == {"tokens_out": 7, "source": "runtime"}


def test_derived_metrics():
    m = derived_metrics({"prompt_tokens": 10, "completion_tokens": 30}, gen_ms=1500)
    assert m == {
        "tokens_in": 10,
        "tokens_out": 30,
        "tok_per_sec": 20.0,
        "source": "derived",
    }
    assert derived_metrics(None, 1000) is None
    assert derived_metrics({}, 1000) is None


# ── Providers: non-streaming ─────────────────────────────────────────────────


@pytest.mark.anyio
async def test_ollama_chat_reports_runtime_metrics_and_usage(http_client):
    with respx.mock:
        respx.post(OLLAMA_CHAT_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "message": {"content": "hi"},
                    "done": True,
                    "eval_count": 40,
                    "eval_duration": 1_000_000_000,
                    "prompt_eval_count": 12,
                    "prompt_eval_duration": 200_000_000,
                },
            )
        )
        p = OllamaProvider("http://localhost:11434", http_client)
        resp = await p.chat([{"role": "user", "content": "hi"}], "m")
    assert resp.metrics["tok_per_sec"] == 40.0
    assert resp.metrics["source"] == "runtime"
    assert resp.usage == {"prompt_tokens": 12, "completion_tokens": 40, "total_tokens": 52}


@pytest.mark.anyio
async def test_openrouter_chat_reports_derived_metrics(http_client):
    with respx.mock:
        respx.post(OPENROUTER_CHAT_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "hi"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 9, "total_tokens": 14},
                },
            )
        )
        p = OpenRouterProvider("sk-test", http_client)
        resp = await p.chat([{"role": "user", "content": "hi"}], "m")
    assert resp.metrics["tokens_out"] == 9
    assert resp.metrics["source"] == "derived"
    assert resp.metrics["tok_per_sec"] > 0


# ── Providers: streaming sentinel ────────────────────────────────────────────


@pytest.mark.anyio
async def test_ollama_stream_emits_metrics_sentinel(http_client):
    body = "\n".join(
        [
            json.dumps({"message": {"content": "a"}, "done": False}),
            json.dumps(
                {
                    "message": {"content": ""},
                    "done": True,
                    "eval_count": 20,
                    "eval_duration": 500_000_000,
                }
            ),
        ]
    )
    with respx.mock:
        respx.post(OLLAMA_CHAT_URL).mock(return_value=httpx.Response(200, text=body))
        p = OllamaProvider("http://localhost:11434", http_client)
        chunks = [
            c
            async for c in p.chat_stream(
                [{"role": "user", "content": "hi"}], "m", emit_metrics=True
            )
        ]
    assert chunks[0] == "a"
    assert chunks[-1] == {"metrics": {"tokens_out": 20, "tok_per_sec": 40.0, "source": "runtime"}}


@pytest.mark.anyio
async def test_ollama_stream_default_stays_text_only(http_client):
    body = "\n".join(
        [
            json.dumps({"message": {"content": "a"}, "done": False}),
            json.dumps({"message": {"content": ""}, "done": True, "eval_count": 20}),
        ]
    )
    with respx.mock:
        respx.post(OLLAMA_CHAT_URL).mock(return_value=httpx.Response(200, text=body))
        p = OllamaProvider("http://localhost:11434", http_client)
        chunks = [c async for c in p.chat_stream([{"role": "user", "content": "hi"}], "m")]
    assert all(isinstance(c, str) for c in chunks)


@pytest.mark.anyio
async def test_openrouter_stream_requests_and_emits_usage(http_client):
    sse = "\n".join(
        [
            "data: " + json.dumps({"choices": [{"delta": {"content": "hi"}}]}),
            "",
            "data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 8}}),
            "",
            "data: [DONE]",
            "",
        ]
    )
    with respx.mock:
        route = respx.post(OPENROUTER_CHAT_URL).mock(
            return_value=httpx.Response(200, text=sse)
        )
        p = OpenRouterProvider("sk-test", http_client)
        chunks = [
            c
            async for c in p.chat_stream(
                [{"role": "user", "content": "hi"}], "m", emit_metrics=True
            )
        ]
    sent = json.loads(route.calls[0].request.content)
    assert sent["stream_options"] == {"include_usage": True}
    assert chunks[0] == "hi"
    final = chunks[-1]
    assert final["metrics"]["tokens_out"] == 8
    assert final["metrics"]["source"] == "derived"


# ── API surfacing ────────────────────────────────────────────────────────────


@pytest.mark.anyio
async def test_stream_done_event_carries_metrics_and_ttft(client: AsyncClient):
    slots = five_slots(s0=SlotConfig(provider="ollama", model="m", enabled=True))
    await configure(client, slots)

    body = "\n".join(
        [
            json.dumps({"message": {"content": "hello"}, "done": False}),
            json.dumps(
                {
                    "message": {"content": ""},
                    "done": True,
                    "eval_count": 10,
                    "eval_duration": 1_000_000_000,
                }
            ),
        ]
    )
    with respx.mock:
        respx.post(OLLAMA_CHAT_URL).mock(return_value=httpx.Response(200, text=body))
        resp = await client.post("/api/chat/stream", json={"prompt": "hi"})

    events = parse_sse(resp.text)
    done = next(d for t, d in events if t == "done")
    assert done["metrics"]["tokens_out"] == 10
    assert done["metrics"]["tok_per_sec"] == 10.0
    assert done["metrics"]["ttft_ms"] >= 0


@pytest.mark.anyio
async def test_api_chat_response_includes_metrics(client: AsyncClient):
    slots = five_slots(s0=SlotConfig(provider="ollama", model="m", enabled=True))
    await configure(client, slots)

    with respx.mock:
        respx.post(OLLAMA_CHAT_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "message": {"content": "hi"},
                    "done": True,
                    "eval_count": 6,
                    "eval_duration": 300_000_000,
                },
            )
        )
        resp = await client.post("/api/chat", json={"prompt": "hi", "slot": 0})

    data = resp.json()
    assert data["response"]["metrics"]["tokens_out"] == 6
    assert data["response"]["metrics"]["source"] == "runtime"


@pytest.mark.anyio
async def test_v1_synth_meta_includes_metrics(client: AsyncClient):
    slots = five_slots(
        s0=SlotConfig(provider="openrouter", model="draft-model", enabled=True),
        s2=SlotConfig(provider="openrouter", model="synth-model", enabled=True),
    )
    await configure(
        client, slots, openrouter_key="sk-test", synth_mode=True, synth_slot=2
    )

    def _resp(content):
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 11, "total_tokens": 15},
            },
        )

    with respx.mock:
        route = respx.post(OPENROUTER_CHAT_URL)
        route.side_effect = [_resp("draft"), _resp("final")]
        resp = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

    meta = resp.json()["fusion_synth"]
    assert meta["metrics"]["tokens_out"] == 11
    assert meta["metrics"]["source"] == "derived"
    draft_meta = meta["responses"]["Slot 0 (draft-model)"]
    assert draft_meta["metrics"]["tokens_out"] == 11
