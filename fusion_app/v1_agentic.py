"""Client-tools support for /v1/chat/completions (agentic synth mode).

The synth model is the sole tool-caller toward the client; draft slots
advise on every turn through a plain-text view of the tool history. All
translation between the OpenAI wire format (function.arguments as a JSON
string) and the internal normalized format (arguments as a dict, see
ChatResponse.tool_calls) lives here, at the /v1 boundary.
"""

import json
from typing import Optional

# Appended to the synth system prompt when the request carries client tools.
AGENTIC_TOOLS_ADDENDUM = """\
The conversation may include tool calls and tool results from earlier turns. \
You can call the listed tools yourself: when the task needs another tool call \
before a final answer is possible, respond with the tool call(s) — the caller \
executes them and returns the results. When you have enough to answer, write \
the final answer directly. Weigh the draft responses as advice on what to do \
next; you decide."""

# Trailing user message for draft models on agentic turns.
DRAFT_AGENTIC_INSTRUCTION = """\
Given the conversation and tool results above, state what should happen next: \
either name the single most useful tool call to make now (tool name plus the \
exact arguments you would pass), or, if no further tool use is needed, give \
your complete final answer to the task. Be concrete and brief."""

DRAFT_CATALOG_HEADER = (
    "The assistant in this conversation can use the following tools. "
    "You cannot execute tools yourself — you advise on their use.\n"
)

TOOL_RESULT_TRUNCATION_NOTICE = "\n[... truncated for draft view]"


def _catalog_entry(spec: dict) -> str:
    fn = spec.get("function") or {}
    name = fn.get("name", "?")
    desc = fn.get("description", "")
    params = fn.get("parameters")
    line = f"- {name}: {desc}".rstrip()
    if params:
        line += f"\n  parameters: {json.dumps(params, separators=(',', ':'))}"
    return line


def render_tool_catalog(client_tools: list[dict]) -> str:
    """Compact plain-text rendering of OpenAI tool specs for draft models."""
    return DRAFT_CATALOG_HEADER + "\n".join(
        _catalog_entry(spec) for spec in client_tools
    )


def normalize_client_messages(messages: list[dict]) -> list[dict]:
    """Translate OpenAI wire-format history to the internal normalized format.

    - assistant tool_calls: {"id","type","function":{"name","arguments":<json str>}}
      → {"id","name","arguments":<dict|None>} (matching ChatResponse.tool_calls)
    - role:"tool" messages: attach "name" resolved from the id→name map built
      from prior assistant tool_calls (OpenAI deprecated the name field, but
      Ollama's wire format needs tool_name).
    Non-tool messages pass through untouched.
    """
    id_to_name: dict[str, str] = {}
    out: list[dict] = []
    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            calls = []
            for i, tc in enumerate(msg["tool_calls"]):
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = None
                if not isinstance(args, dict):
                    args = None
                call_id = tc.get("id") or f"call_{i}"
                name = fn.get("name", "")
                id_to_name[call_id] = name
                calls.append({"id": call_id, "name": name, "arguments": args})
            out.append(
                {
                    "role": "assistant",
                    "content": msg.get("content") or "",
                    "tool_calls": calls,
                }
            )
        elif role == "tool":
            call_id = msg.get("tool_call_id") or ""
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": msg.get("name") or id_to_name.get(call_id, ""),
                    "content": msg.get("content") or "",
                }
            )
        else:
            out.append(msg)
    return out


def wire_tool_calls(tool_calls: list[dict]) -> list[dict]:
    """Translate normalized tool calls back to the OpenAI wire format."""
    return [
        {
            "id": tc.get("id") or f"call_{i}",
            "type": "function",
            "function": {
                "name": tc.get("name", ""),
                "arguments": json.dumps(tc.get("arguments") or {}),
            },
        }
        for i, tc in enumerate(tool_calls)
    ]


def _flatten_call(tc: dict) -> str:
    args = tc.get("arguments")
    rendered = json.dumps(args, separators=(",", ":")) if isinstance(args, dict) else "<malformed arguments>"
    return f"{tc.get('name', '?')}({rendered})"


def draft_view(
    normalized_messages: list[dict],
    client_tools: list[dict],
    max_result_chars: int,
) -> list[dict]:
    """Plain-text conversation view for draft models on agentic turns.

    Tool interactions are flattened to prose so draft models never need to
    speak the tool protocol; the client's tool catalog rides in as an extra
    system message; a trailing instruction asks each draft to propose the
    next action or a final answer.
    """
    view: list[dict] = []
    catalog = {"role": "system", "content": render_tool_catalog(client_tools)}
    # Keep the client's own leading system message(s) first.
    i = 0
    while i < len(normalized_messages) and normalized_messages[i].get("role") == "system":
        view.append(normalized_messages[i])
        i += 1
    view.append(catalog)

    for msg in normalized_messages[i:]:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            calls = ", ".join(_flatten_call(tc) for tc in msg["tool_calls"])
            text = f"[Called tools: {calls}]"
            if msg.get("content"):
                text = f"{msg['content']}\n{text}"
            view.append({"role": "assistant", "content": text})
        elif role == "tool":
            content = msg.get("content") or ""
            if len(content) > max_result_chars:
                content = content[:max_result_chars] + TOOL_RESULT_TRUNCATION_NOTICE
            view.append(
                {
                    "role": "user",
                    "content": f"Tool result ({msg.get('name') or 'unknown'}):\n{content}",
                }
            )
        else:
            view.append(msg)

    view.append({"role": "user", "content": DRAFT_AGENTIC_INSTRUCTION})
    return view
