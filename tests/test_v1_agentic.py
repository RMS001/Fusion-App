"""Tests for client-tools support on /v1/chat/completions (agentic synth mode)."""
import json

import httpx
import pytest
import respx
from httpx import AsyncClient

from fusion_app.config import SlotConfig
from fusion_app.providers.openrouter import OPENROUTER_CHAT_URL
from fusion_app.v1_agentic import (
    DRAFT_AGENTIC_INSTRUCTION,
    draft_view,
    normalize_client_messages,
    render_tool_catalog,
    wire_tool_calls,
)

from .test_streaming import configure, five_slots

CLIENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {"name": "run_tests", "description": "Run the test suite"},
    },
]

WIRE_HISTORY = [
    {"role": "system", "content": "You are OpenCode."},
    {"role": "user", "content": "Fix the bug in app.py"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_abc",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": '{"path": "app.py"}',
                },
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_abc", "content": "def main(): pass"},
]


# ── Unit: wire ↔ normalized translation ─────────────────────────────────────


def test_normalize_client_messages_translates_tool_history():
    normalized = normalize_client_messages(WIRE_HISTORY)
    assert normalized[0] == WIRE_HISTORY[0]
    assert normalized[1] == WIRE_HISTORY[1]
    assert normalized[2] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "call_abc", "name": "read_file", "arguments": {"path": "app.py"}}
        ],
    }
    # Tool result gets `name` resolved from the id→name map (Ollama needs it)
    assert normalized[3] == {
        "role": "tool",
        "tool_call_id": "call_abc",
        "name": "read_file",
        "content": "def main(): pass",
    }


def test_normalize_client_messages_malformed_arguments_become_none():
    msgs = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "t", "arguments": "{not json"},
                }
            ],
        }
    ]
    normalized = normalize_client_messages(msgs)
    assert normalized[0]["tool_calls"][0]["arguments"] is None


def test_wire_tool_calls_roundtrip():
    wire = wire_tool_calls(
        [{"id": "c9", "name": "run_tests", "arguments": {"filter": "api"}}]
    )
    assert wire == [
        {
            "id": "c9",
            "type": "function",
            "function": {"name": "run_tests", "arguments": '{"filter": "api"}'},
        }
    ]


def test_wire_tool_calls_fills_missing_id_and_arguments():
    wire = wire_tool_calls([{"name": "t", "arguments": None}])
    assert wire[0]["id"] == "call_0"
    assert wire[0]["function"]["arguments"] == "{}"


# ── Unit: draft view ─────────────────────────────────────────────────────────


def test_draft_view_flattens_tool_history():
    normalized = normalize_client_messages(WIRE_HISTORY)
    view = draft_view(normalized, CLIENT_TOOLS, max_result_chars=2000)

    # Client system message first, then the tool catalog
    assert view[0] == {"role": "system", "content": "You are OpenCode."}
    assert view[1]["role"] == "system"
    assert "read_file" in view[1]["content"]
    assert "run_tests" in view[1]["content"]

    assert view[2] == {"role": "user", "content": "Fix the bug in app.py"}
    # Assistant tool call flattened to prose, no structured tool_calls left
    assert view[3]["role"] == "assistant"
    assert 'read_file({"path":"app.py"})' in view[3]["content"]
    assert "tool_calls" not in view[3]
    # Tool result becomes a user message
    assert view[4]["role"] == "user"
    assert "Tool result (read_file)" in view[4]["content"]
    assert "def main(): pass" in view[4]["content"]
    # Trailing instruction
    assert view[-1] == {"role": "user", "content": DRAFT_AGENTIC_INSTRUCTION}


def test_draft_view_truncates_large_tool_results():
    normalized = normalize_client_messages(WIRE_HISTORY[:3]) + [
        {"role": "tool", "tool_call_id": "call_abc", "name": "read_file", "content": "x" * 5000}
    ]
    view = draft_view(normalized, CLIENT_TOOLS, max_result_chars=100)
    result_msg = next(m for m in view if "Tool result" in m.get("content", ""))
    assert "truncated for draft view" in result_msg["content"]
    assert len(result_msg["content"]) < 300


def test_render_tool_catalog_includes_parameters():
    catalog = render_tool_catalog(CLIENT_TOOLS)
    assert '"path"' in catalog
    assert "run_tests: Run the test suite" in catalog


# ── Integration: /v1 agentic synth turns ────────────────────────────────────


def _agentic_slots() -> list[SlotConfig]:
    return five_slots(
        s0=SlotConfig(provider="openrouter", model="draft-model", enabled=True),
        s2=SlotConfig(provider="openrouter", model="synth-model", enabled=True),
    )


async def _configure_agentic(client: AsyncClient):
    await configure(
        client,
        _agentic_slots(),
        openrouter_key="sk-test",
        synth_mode=True,
        synth_slot=2,
    )


def _or_response(content=None, tool_calls=None, usage=None):
    message: dict = {"content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return httpx.Response(
        200,
        json={
            "choices": [{"message": message}],
            "usage": usage
            or {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


def _request_bodies(route) -> list[dict]:
    return [json.loads(call.request.content) for call in route.calls]


@pytest.mark.anyio
async def test_v1_agentic_synth_returns_tool_calls(client: AsyncClient):
    """Synth tool_calls surface in OpenAI wire format with finish_reason tool_calls;
    the draft slot deliberates without tools; the synth turn carries them."""
    await _configure_agentic(client)

    with respx.mock:
        route = respx.post(OPENROUTER_CHAT_URL)
        route.side_effect = [
            _or_response(content="I would read app.py first."),  # draft
            _or_response(  # synth decides to call a tool
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path": "app.py"}',
                        },
                    }
                ]
            ),
        ]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Fix the bug in app.py"}],
                "tools": CLIENT_TOOLS,
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    choice = data["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "app.py"}'},
        }
    ]
    assert data["fusion_synth"]["agentic"] is True
    assert "Slot 0 (draft-model)" in data["fusion_synth"]["responses"]

    draft_body, synth_body = _request_bodies(route)
    # Draft call: no tools param, catalog + instruction as plain text
    assert "tools" not in draft_body
    assert any(
        "read_file" in (m.get("content") or "") and m["role"] == "system"
        for m in draft_body["messages"]
    )
    assert draft_body["messages"][-1]["content"] == DRAFT_AGENTIC_INSTRUCTION
    # Synth call: client tools passed through, drafts block appended
    assert synth_body["tools"] == CLIENT_TOOLS
    assert "Draft Responses" in synth_body["messages"][-1]["content"]
    assert "I would read app.py first." in synth_body["messages"][-1]["content"]


@pytest.mark.anyio
async def test_v1_agentic_continuation_turn_redrafts(client: AsyncClient):
    """A continuation turn (tool results in history) still gathers drafts —
    fusion on every turn — and the synth sees the native tool history."""
    await _configure_agentic(client)

    with respx.mock:
        route = respx.post(OPENROUTER_CHAT_URL)
        route.side_effect = [
            _or_response(content="The file is trivial; answer directly."),  # draft
            _or_response(content="main() does nothing — that is the bug."),  # synth
        ]
        resp = await client.post(
            "/v1/chat/completions",
            json={"messages": WIRE_HISTORY, "tools": CLIENT_TOOLS},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["choices"][0]["finish_reason"] == "stop"
    assert data["choices"][0]["message"]["content"] == (
        "main() does nothing — that is the bug."
    )

    draft_body, synth_body = _request_bodies(route)
    # Draft view: flattened prose, never structured tool messages
    assert all(m["role"] != "tool" for m in draft_body["messages"])
    assert any(
        "Tool result (read_file)" in (m.get("content") or "")
        for m in draft_body["messages"]
    )
    # Synth: native history preserved on the wire (real tool_calls + tool msg)
    assert any(m.get("tool_calls") for m in synth_body["messages"])
    assert any(m["role"] == "tool" for m in synth_body["messages"])


@pytest.mark.anyio
async def test_v1_agentic_parallel_tool_calls(client: AsyncClient):
    """Multiple tool_calls in one synth response all reach the client."""
    await _configure_agentic(client)

    with respx.mock:
        route = respx.post(OPENROUTER_CHAT_URL)
        route.side_effect = [
            _or_response(content="draft"),
            _or_response(
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "a"}'},
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "b"}'},
                    },
                ]
            ),
        ]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "read both"}],
                "tools": CLIENT_TOOLS,
            },
        )

    calls = resp.json()["choices"][0]["message"]["tool_calls"]
    assert [c["id"] for c in calls] == ["c1", "c2"]


@pytest.mark.anyio
async def test_v1_agentic_tool_choice_reaches_synth_not_drafts(client: AsyncClient):
    await _configure_agentic(client)

    with respx.mock:
        route = respx.post(OPENROUTER_CHAT_URL)
        route.side_effect = [
            _or_response(content="draft"),
            _or_response(content="final"),
        ]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "tools": CLIENT_TOOLS,
                "tool_choice": "auto",
            },
        )

    assert resp.status_code == 200
    draft_body, synth_body = _request_bodies(route)
    assert "tool_choice" not in draft_body
    assert synth_body["tool_choice"] == "auto"


@pytest.mark.anyio
async def test_v1_agentic_draft_error_does_not_block_synth(client: AsyncClient):
    """A failed draft is reported inside the drafts block; the synth still answers."""
    await _configure_agentic(client)

    with respx.mock:
        route = respx.post(OPENROUTER_CHAT_URL)
        route.side_effect = [
            httpx.Response(500, json={"error": "boom"}),  # draft fails
            _or_response(content="final answer"),  # synth
        ]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "tools": CLIENT_TOOLS,
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["choices"][0]["message"]["content"] == "final answer"
    assert data["fusion_synth"]["responses"]["Slot 0 (draft-model)"]["error"]

    _, synth_body = _request_bodies(route)
    assert "HTTP 500" in synth_body["messages"][-1]["content"]


@pytest.mark.anyio
async def test_v1_agentic_stream_emits_tool_calls_chunk(client: AsyncClient):
    """Streaming agentic turn emits one tool_calls delta, then finish_reason
    tool_calls, then [DONE]."""
    await _configure_agentic(client)

    with respx.mock:
        route = respx.post(OPENROUTER_CHAT_URL)
        route.side_effect = [
            _or_response(content="draft"),
            _or_response(
                tool_calls=[
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "run_tests", "arguments": "{}"},
                    }
                ]
            ),
        ]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "test it"}],
                "tools": CLIENT_TOOLS,
                "stream": True,
            },
        )

    assert resp.status_code == 200
    payloads = [
        line[6:] for line in resp.text.split("\n") if line.startswith("data: ")
    ]
    assert payloads[-1] == "[DONE]"
    chunks = [json.loads(p) for p in payloads[:-1]]
    tc_delta = chunks[0]["choices"][0]["delta"]
    assert tc_delta["tool_calls"][0]["index"] == 0
    assert tc_delta["tool_calls"][0]["function"]["name"] == "run_tests"
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


@pytest.mark.anyio
async def test_v1_agentic_stream_text_final(client: AsyncClient):
    """Streaming agentic turn with a text answer: one content delta + stop."""
    await _configure_agentic(client)

    with respx.mock:
        route = respx.post(OPENROUTER_CHAT_URL)
        route.side_effect = [
            _or_response(content="draft"),
            _or_response(content="the answer"),
        ]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "tools": CLIENT_TOOLS,
                "stream": True,
            },
        )

    payloads = [
        line[6:] for line in resp.text.split("\n") if line.startswith("data: ")
    ]
    assert payloads[-1] == "[DONE]"
    chunks = [json.loads(p) for p in payloads[:-1]]
    assert chunks[0]["choices"][0]["delta"]["content"] == "the answer"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.anyio
async def test_v1_tools_ignored_without_synth_mode(client: AsyncClient):
    """synth_mode off: /v1 stays text-only, tools are ignored (documented)."""
    await configure(
        client,
        five_slots(s0=SlotConfig(provider="openrouter", model="m", enabled=True)),
        openrouter_key="sk-test",
    )

    with respx.mock:
        route = respx.post(OPENROUTER_CHAT_URL)
        route.side_effect = [_or_response(content="plain")]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "tools": CLIENT_TOOLS,
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["choices"][0]["message"]["content"] == "plain"
    assert data["choices"][0]["finish_reason"] == "stop"
    (body,) = _request_bodies(route)
    assert "tools" not in body


@pytest.mark.anyio
async def test_v1_agentic_synth_error_is_502_with_meta(client: AsyncClient):
    await _configure_agentic(client)

    with respx.mock:
        route = respx.post(OPENROUTER_CHAT_URL)
        route.side_effect = [
            _or_response(content="draft"),
            httpx.Response(500, json={"error": "synth down"}),
        ]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "tools": CLIENT_TOOLS,
            },
        )

    assert resp.status_code == 502
    data = resp.json()
    assert "HTTP 500" in data["error"]["message"]
    assert data["fusion_synth"]["agentic"] is True


@pytest.mark.anyio
async def test_v1_agentic_max_tokens_passes_through(client: AsyncClient):
    await _configure_agentic(client)

    with respx.mock:
        route = respx.post(OPENROUTER_CHAT_URL)
        route.side_effect = [
            _or_response(content="draft"),
            _or_response(content="final"),
        ]
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "tools": CLIENT_TOOLS,
                "max_tokens": 123,
            },
        )

    assert resp.status_code == 200
    draft_body, synth_body = _request_bodies(route)
    assert draft_body["max_tokens"] == 123
    assert synth_body["max_tokens"] == 123
