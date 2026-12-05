"""
Race view backend: opt-in provider thinking channels, the inline <think>
splitter, thinking/use_tools in chat_all_stream, thinking events on
/api/chat/stream, and the /api/race/stream + /api/races storage routes.
All offline (respx-mocked); races are written to a temp dir (conftest).
"""
import json
import re

import httpx
import pytest
import respx
from httpx import AsyncClient

import fusion_app.panel as panel_module
from fusion_app import races
from fusion_app.config import FusionConfig, SlotConfig
from fusion_app.panel import PanelManager
from fusion_app.providers import OllamaProvider, OpenRouterProvider
from fusion_app.providers.base import ThinkSplitter, derived_metrics
from fusion_app.providers.openrouter import OPENROUTER_CHAT_URL

from .test_streaming import OLLAMA_CHAT_URL, configure, five_slots, parse_sse
from .test_tools import FakeTool

LLAMA_URL = "http://llama.local:8080/v1"
MSGS = [{"role": "user", "content": "hi"}]


@pytest.fixture
async def http_client():
    async with httpx.AsyncClient() as c:
        yield c


def ollama_thinking_ndjson(*chunks: dict) -> str:
    """chunks are message dicts, e.g. {"thinking": "hm"} / {"content": "ok"}."""
    lines = [json.dumps({"message": m, "done": False}) for m in chunks]
    lines.append(json.dumps({"message": {"content": ""}, "done": True, "eval_count": 3}))
    return "\n".join(lines)


def openai_delta_sse(*deltas: dict, usage: dict = None) -> str:
    lines = []
    for d in deltas:
        lines += ["data: " + json.dumps({"choices": [{"delta": d}]}), ""]
    if usage:
        lines += ["data: " + json.dumps({"choices": [], "usage": usage}), ""]
    lines += ["data: [DONE]", ""]
    return "\n".join(lines)


# ── Providers ───────────────────────────────────────────────────────────────


@pytest.mark.anyio
async def test_ollama_thinking_channel(http_client):
    body = ollama_thinking_ndjson({"thinking": "hm"}, {"thinking": "m"}, {"content": "ok"})
    p = OllamaProvider("http://localhost:11434", http_client)
    with respx.mock:
        route = respx.post(OLLAMA_CHAT_URL).mock(return_value=httpx.Response(200, text=body))
        off = [c async for c in p.chat_stream(MSGS, "m")]
        on = [c async for c in p.chat_stream(MSGS, "m", emit_thinking=True)]
        # No request-body change: `think` is never sent.
        assert all("think" not in json.loads(c.request.content) for c in route.calls)
    assert off == ["ok"]
    assert on == [{"thinking": "hm"}, {"thinking": "m"}, "ok"]


@pytest.mark.anyio
async def test_openai_compat_thinking_channel(http_client):
    body = openai_delta_sse(
        {"reasoning_content": "a"},
        {"reasoning": "b"},
        # Some servers send both fields with identical text — emit once.
        {"reasoning_content": "c", "reasoning": "c"},
        {"content": "ans"},
    )
    p = OpenRouterProvider("", http_client, base_url=LLAMA_URL)
    with respx.mock:
        respx.post(f"{LLAMA_URL}/chat/completions").mock(
            return_value=httpx.Response(200, text=body)
        )
        off = [c async for c in p.chat_stream(MSGS, "m")]
        on = [c async for c in p.chat_stream(MSGS, "m", emit_thinking=True)]
    assert off == ["ans"]
    assert on == [{"thinking": "a"}, {"thinking": "b"}, {"thinking": "c"}, "ans"]


@pytest.mark.anyio
async def test_openrouter_reasoning_tokens_in_metrics(http_client):
    usage = {
        "prompt_tokens": 5,
        "completion_tokens": 20,
        "completion_tokens_details": {"reasoning_tokens": 12},
    }
    body = openai_delta_sse({"reasoning": "x"}, {"content": "y"}, usage=usage)
    p = OpenRouterProvider("sk-test", http_client)
    with respx.mock:
        respx.post(OPENROUTER_CHAT_URL).mock(return_value=httpx.Response(200, text=body))
        out = [c async for c in p.chat_stream(MSGS, "m", emit_metrics=True, emit_thinking=True)]
    assert out[-1]["metrics"]["reasoning_tokens"] == 12
    assert "reasoning_tokens" not in derived_metrics({"completion_tokens": 3}, 100)


# ── ThinkSplitter ───────────────────────────────────────────────────────────


def _run_splitter(chunks: list[str]) -> list[tuple[str, str]]:
    s = ThinkSplitter()
    pieces = []
    for c in chunks:
        pieces += s.feed(c)
    pieces += s.flush()
    # Merge adjacent same-kind pieces so assertions don't depend on chunking.
    merged: list[tuple[str, str]] = []
    for kind, text in pieces:
        if merged and merged[-1][0] == kind:
            merged[-1] = (kind, merged[-1][1] + text)
        else:
            merged.append((kind, text))
    return merged


def test_think_splitter_whole_tags():
    assert _run_splitter(["<think>reason</think>answer"]) == [
        ("thinking", "reason"),
        ("answer", "answer"),
    ]


def test_think_splitter_tags_split_across_chunks():
    chunks = ["pre <th", "ink>re", "ason</thi", "nk> ans", "wer"]
    assert _run_splitter(chunks) == [
        ("answer", "pre "),
        ("thinking", "reason"),
        ("answer", " answer"),
    ]
    # One char at a time.
    text = "<think>abc</think>xyz<think>2</think>end"
    assert _run_splitter(list(text)) == [
        ("thinking", "abc"),
        ("answer", "xyz"),
        ("thinking", "2"),
        ("answer", "end"),
    ]


def test_think_splitter_holds_partial_tag_then_flushes():
    s = ThinkSplitter()
    assert s.feed("a <thi") == [("answer", "a ")]
    assert s.flush() == [("answer", "<thi")]


def test_think_splitter_bare_close_tag_is_answer():
    # ornith-style leading </think> without an opening tag is out of scope.
    assert _run_splitter(["reasoning</think>answer"]) == [
        ("answer", "reasoning</think>answer")
    ]


# ── chat_all_stream ─────────────────────────────────────────────────────────


def _one_ollama_slot(**slot_kwargs) -> FusionConfig:
    cfg = FusionConfig()
    cfg.slots[0] = SlotConfig(provider="ollama", model="m0", enabled=True, **slot_kwargs)
    for i in range(1, 5):
        cfg.slots[i].enabled = False
    cfg.synth_slot = -1
    return cfg


@pytest.mark.anyio
async def test_chat_all_stream_thinking_events(http_client):
    body = ollama_thinking_ndjson(
        {"thinking": "chan"}, {"content": "<think>inl"}, {"content": "ine</think>Ans"}
    )
    manager = PanelManager(_one_ollama_slot(), http_client)
    with respx.mock:
        respx.post(OLLAMA_CHAT_URL).mock(return_value=httpx.Response(200, text=body))
        events = [e async for e in manager.chat_all_stream(MSGS, thinking=True)]

    thinking = "".join(e["content"] for e in events if e["type"] == "thinking")
    tokens = "".join(e["content"] for e in events if e["type"] == "token")
    assert thinking == "chaninline"
    assert tokens == "Ans"
    done = events[-1]
    assert done["type"] == "done"
    assert done["full_content"] == "Ans"
    m = done["metrics"]
    assert m["thinking_chunks"] == 3 and m["answer_chunks"] == 1
    assert "ttft_ms" in m and "first_answer_ms" in m
    assert m["ttft_ms"] <= m["first_answer_ms"]


@pytest.mark.anyio
async def test_chat_all_stream_default_unchanged(http_client):
    body = ollama_thinking_ndjson({"thinking": "chan"}, {"content": "<think>x</think>A"})
    manager = PanelManager(_one_ollama_slot(), http_client)
    with respx.mock:
        respx.post(OLLAMA_CHAT_URL).mock(return_value=httpx.Response(200, text=body))
        events = [e async for e in manager.chat_all_stream(MSGS)]
    assert [e["type"] for e in events] == ["token", "done"]
    assert events[-1]["full_content"] == "<think>x</think>A"
    assert "thinking_chunks" not in events[-1]["metrics"]


@pytest.mark.anyio
async def test_chat_all_stream_no_answer_omits_first_answer_ms(http_client):
    body = ollama_thinking_ndjson({"thinking": "only"})
    manager = PanelManager(_one_ollama_slot(), http_client)
    with respx.mock:
        respx.post(OLLAMA_CHAT_URL).mock(return_value=httpx.Response(200, text=body))
        events = [e async for e in manager.chat_all_stream(MSGS, thinking=True)]
    m = events[-1]["metrics"]
    assert m["answer_chunks"] == 0 and "first_answer_ms" not in m


@pytest.mark.anyio
async def test_chat_all_stream_use_tools_false_streams_tooled_slot(http_client, monkeypatch):
    monkeypatch.setattr(panel_module, "build_tools", lambda c, cl: [FakeTool()])
    manager = PanelManager(_one_ollama_slot(tools_enabled=True), http_client)
    body = ollama_thinking_ndjson({"content": "Hel"}, {"content": "lo"})
    with respx.mock:
        route = respx.post(OLLAMA_CHAT_URL).mock(return_value=httpx.Response(200, text=body))
        events = [e async for e in manager.chat_all_stream(MSGS, use_tools=False)]
        sent = json.loads(route.calls[0].request.content)
    assert [e["type"] for e in events] == ["token", "token", "done"]
    assert sent["stream"] is True and "tools" not in sent


# ── /api/chat/stream ────────────────────────────────────────────────────────


@pytest.mark.anyio
async def test_panel_stream_emits_thinking_and_synth_sees_none(client: AsyncClient):
    slots = five_slots(
        s0=SlotConfig(provider="ollama", model="llama3.2", enabled=True),
        s2=SlotConfig(provider="openrouter", model="synth/model", enabled=True),
    )
    await configure(client, slots, openrouter_key="sk-test", synth_mode=True, synth_slot=2)
    body = ollama_thinking_ndjson(
        {"thinking": "SECRET1"}, {"content": "<think>SECRET2</think>"}, {"content": "Draft"}
    )
    with respx.mock:
        respx.post(OLLAMA_CHAT_URL).mock(return_value=httpx.Response(200, text=body))
        synth_route = respx.post(OPENROUTER_CHAT_URL).mock(
            return_value=httpx.Response(
                200, text=openai_delta_sse({"content": "synthesized"})
            )
        )
        resp = await client.post("/api/chat/stream", json={"prompt": "hi"})
        synth_request = json.loads(synth_route.calls[0].request.content)

    events = parse_sse(resp.text)
    thinking = "".join(d["content"] for t, d in events if t == "thinking")
    assert thinking == "SECRET1SECRET2"
    assert all(d["slot"] == 0 for t, d in events if t == "thinking")
    done = next(d for t, d in events if t == "done")
    assert done["full_content"] == "Draft"

    synth_input = json.dumps(synth_request["messages"])
    assert "Draft" in synth_input
    assert "SECRET" not in synth_input and "think>" not in synth_input
    assert next(d for t, d in events if t == "synth")["content"] == "synthesized"


# ── /api/race/stream + storage ──────────────────────────────────────────────


async def _run_race(client: AsyncClient, monkeypatch) -> list[tuple[str, dict]]:
    # Tools on slot 0 must be ignored by the race (use_tools=False).
    monkeypatch.setattr(panel_module, "build_tools", lambda c, cl: [FakeTool()])
    slots = five_slots(
        s0=SlotConfig(provider="ollama", model="llama3.2", enabled=True, tools_enabled=True),
        s1=SlotConfig(provider="openrouter", model="bad/model", enabled=True),
        s2=SlotConfig(provider="openrouter", model="synth/model", enabled=False),
    )
    # synth_mode on: the race still treats every enabled slot as a racer.
    await configure(client, slots, openrouter_key="sk-test", synth_mode=True, synth_slot=0)
    body = ollama_thinking_ndjson({"thinking": "hmm"}, {"content": "Ans"})
    with respx.mock:
        respx.post(OLLAMA_CHAT_URL).mock(return_value=httpx.Response(200, text=body))
        respx.post(OPENROUTER_CHAT_URL).mock(return_value=httpx.Response(500, json={"e": 1}))
        resp = await client.post(
            "/api/race/stream", json={"prompt": "race me", "system_prompt": "be fast"}
        )
    assert resp.status_code == 200
    return parse_sse(resp.text)


@pytest.mark.anyio
async def test_race_stream_event_shapes(client: AsyncClient, monkeypatch):
    events = await _run_race(client, monkeypatch)
    types = [t for t, _ in events]
    assert types[0] == "meta" and types[-1] == "race_end"
    assert "synth_start" not in types and "synth" not in types and "tool_call" not in types

    meta = events[0][1]
    assert meta["type"] == "meta" and meta["status"] == "started"
    assert re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}", meta["race_id"])
    assert meta["started_at"].endswith("+00:00")
    assert meta["slots"] == [
        {"slot": 0, "model": "llama3.2", "provider": "ollama"},
        {"slot": 1, "model": "bad/model", "provider": "openrouter"},
    ]

    body_events = [d for t, d in events[1:-1]]
    for d in body_events:
        assert isinstance(d["t_ms"], int) and d["t_ms"] >= 0
        assert "full_content" not in d

    s0 = [d for d in body_events if d["slot"] == 0]
    assert [d["type"] for d in s0] == ["thinking", "token", "done"]
    assert s0[0] == {"type": "thinking", "slot": 0, "content": "hmm", "t_ms": s0[0]["t_ms"]}
    assert s0[1] == {"type": "token", "slot": 0, "content": "Ans", "t_ms": s0[1]["t_ms"]}
    done = s0[2]
    assert set(done) == {"type", "slot", "model", "latency_ms", "metrics", "t_ms"}
    assert done["model"] == "llama3.2"
    assert done["metrics"]["thinking_chunks"] == 1 and done["metrics"]["answer_chunks"] == 1

    err = next(d for d in body_events if d["slot"] == 1)
    assert set(err) == {"type", "slot", "error", "t_ms"} and "HTTP 500" in err["error"]

    end = events[-1][1]
    assert end == {
        "type": "race_end",
        "race_id": meta["race_id"],
        "t_ms": end["t_ms"],
        "saved": True,
    }
    assert end["t_ms"] >= max(d["t_ms"] for d in body_events)


@pytest.mark.anyio
async def test_race_saved_listed_fetched_deleted(client: AsyncClient, monkeypatch, tmp_path):
    events = await _run_race(client, monkeypatch)
    race_id = events[0][1]["race_id"]
    assert races.RACES_DIR == tmp_path / "races"
    assert (tmp_path / "races" / f"{race_id}.json").is_file()

    full = (await client.get(f"/api/races/{race_id}")).json()
    assert full["id"] == race_id
    assert full["prompt"] == "race me" and full["system_prompt"] == "be fast"
    assert full["created_at"] == events[0][1]["started_at"]
    assert full["slots"] == events[0][1]["slots"]
    assert full["events"] == [d for _, d in events[1:-1]]
    assert full["duration_ms"] == events[-1][1]["t_ms"]

    listing = (await client.get("/api/races")).json()["races"]
    assert len(listing) == 1
    summary = listing[0]
    assert summary["id"] == race_id and summary["prompt"] == "race me"
    assert summary["duration_ms"] == full["duration_ms"]
    results = sorted(summary["results"], key=lambda r: r["slot"])
    assert results[0]["slot"] == 0 and results[0]["model"] == "llama3.2"
    assert results[0]["error"] is None and results[0]["latency_ms"] > 0
    assert results[1]["slot"] == 1 and results[1]["model"] == "bad/model"
    assert results[1]["latency_ms"] is None and "HTTP 500" in results[1]["error"]

    assert (await client.delete(f"/api/races/{race_id}")).json() == {"deleted": True}
    assert (await client.get(f"/api/races/{race_id}")).status_code == 404
    assert (await client.delete(f"/api/races/{race_id}")).status_code == 404
    assert (await client.get("/api/races")).json() == {"races": []}


@pytest.mark.anyio
async def test_races_listed_newest_first(client: AsyncClient):
    for rid, ts in [
        ("20260101-000000-aaaaaa", "2026-01-01T00:00:00+00:00"),
        ("20260301-000000-bbbbbb", "2026-03-01T00:00:00+00:00"),
        ("20260201-000000-cccccc", "2026-02-01T00:00:00+00:00"),
    ]:
        races.save_race(
            {
                "id": rid,
                "created_at": ts,
                "prompt": "p",
                "system_prompt": None,
                "slots": [],
                "duration_ms": 1,
                "events": [],
            }
        )
    ids = [r["id"] for r in (await client.get("/api/races")).json()["races"]]
    assert ids == ["20260301-000000-bbbbbb", "20260201-000000-cccccc", "20260101-000000-aaaaaa"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "bad_id",
    [
        "nope",
        "20260101-000000-ABCDEF",
        "20260101-000000-abcdef0",
        "..%2F..%2Fconfig",
        "20260101-000000-abcdef%0A",
    ],
)
async def test_invalid_race_id_404(client: AsyncClient, tmp_path, bad_id):
    # A real file the traversal attempt might otherwise reach.
    (tmp_path / "config.json").write_text("{}")
    assert (await client.get(f"/api/races/{bad_id}")).status_code == 404
    assert (await client.delete(f"/api/races/{bad_id}")).status_code == 404
    assert (tmp_path / "config.json").exists()


@pytest.mark.anyio
async def test_race_not_saved_on_client_disconnect(client: AsyncClient, tmp_path):
    """ASGITransport buffers whole responses, so drive the endpoint's body
    iterator directly and close it mid-race, as Starlette does on disconnect."""
    slots = five_slots(s0=SlotConfig(provider="ollama", model="llama3.2", enabled=True))
    await configure(client, slots)
    route = next(r for r in client._transport.app.routes if getattr(r, "path", "") == "/api/race/stream")
    body_cls = route.endpoint.__annotations__["body"]
    ndjson = ollama_thinking_ndjson({"content": "a"}, {"content": "b"})
    with respx.mock:
        respx.post(OLLAMA_CHAT_URL).mock(return_value=httpx.Response(200, text=ndjson))
        response = await route.endpoint(body_cls(prompt="x"))
        it = response.body_iterator
        assert (await it.__anext__()).startswith("event: meta")
        assert (await it.__anext__()).startswith("event: token")
        await it.aclose()  # client gone before race_end
    assert not (tmp_path / "races").exists()
