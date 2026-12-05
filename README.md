# Fusion App — Multi-LLM Panel

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)

Run up to **5 LLMs side-by-side** — OpenRouter cloud models + Ollama local models (across as many machines as you own) — from one dashboard with a REST API. Or run your own fusion model in OpenCode, Open WebUI, or anything that takes an OpenAI-compatible endpoint.

![Fusion App — A Multi-LLM Panel for the Rest of Us](docs/hero.png)

Use it two ways:

- **Compare** — send one prompt to every model at once and read the answers side by side. Great for evaluating a new local model against ones you trust, or cloud vs. local.
- **Synthesize** — designate one slot as the **Synthesizer**: it reads all the other models' drafts and merges the best parts into a single, corrected answer (the [Mixture-of-Agents](https://arxiv.org/abs/2406.04692) pattern, self-hosted).

![The Panel view with three slots configured across OpenRouter and two Ollama nodes](docs/home.png)
*The Panel: an OpenRouter synth slot plus two Ollama models on different machines, each with fact-checking tools enabled.*

> **Project status:** stable and feature-complete. Not actively maintained — issues and PRs may not receive timely responses.

## Quick Start

Requires **Python 3.10+**. You'll also want at least one model source: an [OpenRouter](https://openrouter.ai) API key, a local [Ollama](https://ollama.com) install, or both.

**1. Clone and install**

```bash
git clone https://github.com/RMS001/Fusion-App.git
cd Fusion-App
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**2. Start the server**

```bash
python3 main.py              # default: http://127.0.0.1:8000
python3 main.py --port 8001  # pick another port if 8000 is taken
```

**3. Open the dashboard** at [http://localhost:8000](http://localhost:8000), then follow [Configuration](#configuration) to set up your model slots.

```bash
# sanity check
curl http://localhost:8000/health
```

## Features

- **5 model slots** — each independently configured with any model from OpenRouter or Ollama
- **Per-slot URL override** — point individual slots to different Ollama nodes on your network
- **OpenRouter support** — access 300+ cloud models (GPT-4o, Claude, Gemini, Llama, DeepSeek, etc.)
- **Ollama support** — run local models (Llama 3.2, Mistral, Qwen, etc.) on one or many machines
- **Any OpenAI-compatible server** — point a slot at `llama-server`, vLLM, or any other self-hosted `/v1` endpoint (provider **OpenAI-compatible** + URL override); no API key needed
- **Parallel inference** — sends your prompt to all enabled slots simultaneously
- **Streaming (SSE)** — token-by-token streaming to the UI or API consumers
- **Synthesizer** — designate one slot as a "synth" to merge responses from all other models into a single optimal answer
- **Streaming synthesis** — the synth model's output streams token-by-token through `/v1/chat/completions`, so connected clients see tokens immediately
- **Custom synth prompt** — customize how the synthesizer merges responses via the UI or API
- **Built-in fact-checking tools** — opt-in per slot: current library docs (Context7), web search, and URL fetch/HEAD checks let a model verify versions, APIs, and CDN paths against live sources before answering (see **Tools**)
- **Persistent config** — API keys and slot configuration saved to `~/.fusion_app/config.json` (file is `0600`; keys never leave the machine unmasked)
- **Private API key** — one key secures **all** `/api/*` and `/v1/*` endpoints; the server refuses to bind to a non-loopback address without one (override with `--insecure`)
- **Model discovery** — fetch available models from either provider with one click
- **Race tab** — one prompt, every enabled slot racing side by side: live tok/s, thinking vs answer tokens, charts that fill in real time, and record/replay of every run (see [Race tab](#race-tab))
- **Thinking capture** — a reasoning model's thinking streams separately from its answer and shows dimmed in the Race and Panel views; the synthesizer never sees it
- **Benchmark metrics** — TTFT, tokens/sec, and token counts on every response, with a side-by-side comparison table per run; Ollama numbers come from the runtime itself, never estimated
- **"Solar Forge" dashboard** — solarized-light web UI with five views: Panel, Race (live model race with record/replay), a Settings dashboard, a dedicated Synth Prompt editor (with the runtime addenda shown read-only), and built-in Instructions covering OpenWebUI/OpenCode/AnythingLLM setup
- **REST API** — every feature exposed via clean HTTP endpoints for agent integration
- **OpenAI-compatible API** — use the whole panel as a single "model" from Open WebUI, OpenCode, any OpenAI SDK, or custom scripts
- **Agentic tool calling** — with synth mode on, `/v1` accepts client `tools` and every turn of the tool loop runs the full panel (see [Agentic tool calling on /v1](#agentic-tool-calling-on-v1))

## Project Structure

```
fusion-app/
├── main.py                         # Entry point
├── requirements.txt                # Python dependencies
├── fusion_app/
│   ├── __init__.py
│   ├── config.py                   # Config persistence (~/.fusion_app/config.json)
│   ├── panel.py                    # Panel orchestrator (5-slot manager + synthesizer)
│   ├── api.py                      # FastAPI application (all routes)
│   ├── providers/
│   │   ├── base.py                 # Abstract LLM provider interface
│   │   ├── openrouter.py           # OpenRouter cloud API
│   │   └── ollama.py               # Ollama local API
│   ├── tools/
│   │   ├── base.py                 # Tool interface
│   │   ├── registry.py             # Assembles enabled tools; dispatches calls
│   │   ├── context7.py             # Library documentation lookup (Context7)
│   │   └── web.py                  # web_search + web_fetch (SSRF-guarded)
│   └── static/
│       ├── index.html              # Dashboard UI
│       ├── style.css
│       ├── app.js
│       └── race.js                 # Race tab (live + replay)
├── tests/
│   ├── conftest.py                 # Shared fixtures (temp config, test client)
│   ├── test_api.py                 # API endpoint tests
│   ├── test_providers.py           # Provider parsing/contract tests (mocked HTTP)
│   ├── test_streaming.py           # SSE streaming contract tests (mocked HTTP)
│   └── test_tools.py               # Tool loop, SSRF, provider tool-call tests
└── .gitignore
```

## Usage

### Web Dashboard

1. Start the server: `python3 main.py`
2. Open `http://localhost:8000` in your browser
3. (Optional) Click **Settings** to:
   - Add your OpenRouter API key
   - Change the Ollama base URL
   - Set a **Synth Model Slot** to merge other model responses into one answer
   - Toggle **Synth Mode (auto)** to automatically run the synthesizer on every chat
   - Customize the **Synth System Prompt** to control how responses are merged
   - Set a **Private API Key** to secure the `/api/*` and `/v1/*` endpoints (required before exposing the server beyond localhost)
4. Toggle slots on/off, select providers, and pick models
5. Optionally set a **URL Override** per slot to target different Ollama nodes
6. Type a prompt and click **Send to All**, **Stream**, or **⚡ Synthesize** — each send saves the current slot settings first, so what the cards show is what runs

### REST API

The API auto-generates OpenAPI docs at `http://localhost:8000/docs`.

#### Config

```bash
# Get current config
curl http://localhost:8000/api/config

# Update config (API keys, slots, etc.)
curl -X PUT http://localhost:8000/api/config \
  -H "Content-Type: application/json" \
  -d '{
    "openrouter_key": "sk-or-v1-...",
    "ollama_base_url": "http://localhost:11434",
    "synth_mode": true,
    "synth_slot": 4,
    "slots": [
      {"provider": "ollama", "model": "qwen-coder-80b", "enabled": true, "base_url_override": "http://192.168.1.10:11434"},
      {"provider": "ollama", "model": "llama-3.3-70b",  "enabled": true, "base_url_override": "http://192.168.1.11:11434"},
      {"provider": "ollama", "model": "gpt-oss-120b",   "enabled": true, "base_url_override": "http://192.168.1.12:11434"},
      {"provider": "openrouter", "model": "",            "enabled": false},
      {"provider": "openrouter", "model": "deepseek/deepseek-v4-pro", "enabled": true}
    ]
  }'
```

#### Chat

```bash
# Send to all enabled slots
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is the capital of France?"}'

# Send to a specific slot only
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello", "slot": 0}'

# With a system prompt
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain quantum computing", "system_prompt": "You are a physicist."}'

# Streaming (Server-Sent Events)
curl -N -X POST http://localhost:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Count to 10 slowly."}'
```

#### Model Discovery

```bash
# List all OpenRouter models
curl http://localhost:8000/api/models/openrouter

# List all local Ollama models
curl http://localhost:8000/api/models/ollama

# List models on a specific Ollama node (e.g. a slot's URL override)
curl "http://localhost:8000/api/models/ollama?base_url=http://192.168.1.11:11434"
```

#### Health

```bash
curl http://localhost:8000/health
```

### Synthesizer

The synthesizer feature lets you use one model to merge the responses from all other models into a single, optimal answer.

**How to set it up:**
1. Open the dashboard at `http://localhost:8000`
2. Click **Settings** and find the **Synth Model Slot** dropdown
3. Choose which slot (0-4) will act as the synthesizer
4. Make sure that slot has a capable model configured (e.g. `deepseek/deepseek-v4-pro`, `gpt-4o`, `anthropic/claude-sonnet-4.5`)
5. Make sure at least one other slot is enabled with a model
6. Type a prompt and click the **⚡ Synthesize** button

**How it works:**
1. The prompt is sent to all **enabled non-synth** slots in parallel
2. All responses are collected and combined into a meta-prompt
3. The meta-prompt is sent to the synth model with instructions to:
   - Identify the strongest reasoning and most accurate content from each draft
   - Fix any bugs, hallucinations, or errors
   - Merge the best elements into a single, clean, definitive answer
4. The synthesized response appears in the purple **Synth Output** panel below the main responses

**Custom synth prompt:**
You can customize the synthesizer's behavior in the **Synth Prompt** tab — a dedicated editor with a live character/token count, a reset-to-default button, and a read-only view of the addenda the server appends at runtime:

![The Synth Prompt tab with the editor and runtime addenda](docs/sys-prompt.png)
*The Synth Prompt tab: your prompt on top, what the server appends at runtime below — the effective prompt is never a mystery.*

For example, for coding tasks:

```
You are an expert Meta-Developer. Below are proposed code solutions from specialized sub-agents.
Your task is to synthesize the ultimate, optimal code solution. Identify the most efficient logic,
fix any bugs or hallucinations, and provide the final, clean code output.
```

Or a **solve-first** variant: instead of merging the drafts, the synthesizer forms its own
answer independently and then uses the drafts only as an audit checklist. This guards against
anchoring on the drafts and against splicing conflicting approaches together:

```
You are the lead engineer producing the final, authoritative answer to the
user's prompt. Two other engineers have independently drafted candidate
responses, provided below as advisory input only. They are unvetted and may
be confidently wrong.

Your own solution is the default. The drafts exist only to catch things you
missed — not to replace your judgment. A draft earns a change only when you
can name the specific bug, edge case, requirement, or API detail it gets
right and you got wrong. Absent that, ignore it.

Process:

1. Solve the problem completely on your own FIRST. Before reading the drafts
   for content, work out your own full solution and the reasoning behind
   every load-bearing decision. This is your baseline and your default
   output.

2. Only then audit the drafts against your baseline. For each difference:
   - Adopt a draft's choice only if you can state the concrete, specific
     reason it is correct and yours is not. "It looks more complete, has
     more features, is longer, or is better commented" is NOT a reason.
     Volume, polish, and confident tone are not evidence of correctness.
   - When a draft conflicts with your baseline on a foundational choice,
     keep the one you can independently justify as correct from your own
     knowledge. Never blend, average, or splice two conflicting approaches:
     a merge of two individually-working solutions often works worse than
     either alone.
   - Draft agreement is not evidence. Both drafts can share the same
     mistake. Two drafts using the same API, URL, version, or pattern does
     not make it correct.

3. Verify instead of trusting plausibility. When fact-checking tools are
   available to you (documentation lookup, web search, URL fetch), use them
   to settle every claim whose correctness depends on current external
   state: dependency/CDN URLs and versions, library loading patterns, API
   signatures, and any point where the drafts disagree with you or with
   each other. Check your own baseline's claims too, not just the drafts' —
   a URL you intend to ship gets fetched, not assumed, and a URL that
   resolves is still not proof the usage is right: for library loading
   (CDN scripts, ES modules, import maps) confirm the documented loading
   pattern, not just that the file exists. Verified evidence
   outranks everything: if a check proves your baseline wrong, change it;
   if it proves a draft wrong, discard that part no matter how plausible it
   reads. When no tools are available or a check fails, do not guess —
   default to the approach you independently know to be correct and
   long-term stable, and treat any draft interface, version, or URL you
   cannot independently vouch for as suspect.

4. If both drafts are wrong, weaker, or take an inferior approach, discard
   them entirely and ship your baseline.

Produce only the final, complete, authoritative answer. Write as the sole
respondent: no mention of drafts, other engineers, tools, verification, or
your review process. For code: complete and runnable with no placeholders,
using dependency versions, import mechanisms, and APIs you are confident
are current and correct.
```

Step 3 degrades cleanly whether the synth slot has **Tools** enabled or not
(its "when no tools are available" branch is the tools-off behavior), so the
same prompt works in both configurations. With tools on, the server also
appends its own short fact-checking instruction at runtime — redundant with
step 3 but consistent, which is harmless.

Note: solve-first synthesis spends more time thinking before the first output token —
the SSE heartbeats (see *Timeouts & long silent windows* below) keep the stream alive
through that window.

**API usage:**

```bash
# Synthesize all responses
curl -X POST http://localhost:8000/api/synth \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain quantum computing"}'

# Synthesize with system prompt
curl -X POST http://localhost:8000/api/synth \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Write a poem", "system_prompt": "You are a poet."}'
```

The synth endpoint returns:
```json
{
  "synth_slot": 4,
  "synth_model": "deepseek/deepseek-v4-pro",
  "responses": {
    "Slot 0 (qwen-coder-80b)": { "content": "...", "model": "...", "latency_ms": 1234 },
    "Slot 1 (llama-3.3-70b)": { "content": "...", "model": "...", "latency_ms": 5678 }
  },
  "synthesis": {
    "content": "The merged, optimal response combining the best of all drafts...",
    "model": "deepseek/deepseek-v4-pro",
    "latency_ms": 2345
  }
}
```

### Multi-Node Ollama Setup

Run different models on different machines by setting `base_url_override` per slot:

```json
{
  "slots": [
    {"provider": "ollama", "model": "qwen-coder-80b", "enabled": true, "base_url_override": "http://192.168.1.10:11434"},
    {"provider": "ollama", "model": "llama-3.3-70b",  "enabled": true, "base_url_override": "http://192.168.1.11:11434"},
    {"provider": "ollama", "model": "gpt-oss-120b",   "enabled": true, "base_url_override": "http://192.168.1.12:11434"},
    {"provider": "openrouter", "model": "",            "enabled": false},
    {"provider": "openrouter", "model": "deepseek/deepseek-v4-pro", "enabled": true}
  ]
}
```

Each slot talks to its own Ollama node independently. Slots without `base_url_override` fall back to the global `ollama_base_url`.

### Chat UI & Agent Integration (OpenAI-compatible)

Fusion App exposes an **OpenAI-compatible API** at `/v1/chat/completions` and advertises itself as a single model named **`fusion-panel`**, so any tool that speaks the OpenAI protocol can treat your whole panel as one model.

| Integration | How to Connect |
|---|---|
| **Open WebUI** | Add an OpenAI API connection pointing at Fusion (steps below) — `fusion-panel` appears in the model dropdown |
| **OpenCode / agent tools** | Point your tool to `POST /v1/chat/completions` with `model: "fusion-panel"` |
| **Any OpenAI SDK** | Set `base_url` to `http://localhost:8000/v1` and `api_key` to your private key (if set) |
| **Custom scripts** | `requests.post("http://localhost:8000/v1/chat/completions", json={"messages": [...]})` |

#### Using the panel from Open WebUI

1. If Open WebUI runs on a **different machine**, Fusion must listen beyond localhost. Set a **Private API Key** in Settings first (the server refuses non-loopback binds without one), then restart with `python3 main.py --host 0.0.0.0`.
2. In Open WebUI: **Admin Panel → Settings → Connections → OpenAI API**, add a connection:
   - **URL**: `http://<fusion-host>:8000/v1`
   - **Key**: your Fusion private API key (anything non-empty if you didn't set one)
3. Select **`fusion-panel`** in the model dropdown of any chat.

![fusion-panel selected as a model in Open WebUI](docs/openwebui.jpg)

With **Synth mode ON**, every message you send from Open WebUI fans out to all enabled slots and streams back the synthesized answer (the individual drafts ride along in a `fusion_synth` metadata field). With it off, replies come from the first enabled slot only — the side-by-side view is a dashboard feature.

#### Usage

```bash
# Without auth (no private API key set)
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'

# With auth header
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-my-key" \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'

# Streaming (works with synth mode — synth output streams token-by-token)
curl -N http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Count to 5"}], "stream": true}'

# Multi-turn conversation (full message history is forwarded)
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[
    {"role":"system","content":"You are a physicist."},
    {"role":"user","content":"What is gravity?"},
    {"role":"assistant","content":"Gravity is..."},
    {"role":"user","content":"Explain more about general relativity"}
  ]}'
```

**How synth mode interacts with `/v1/chat/completions`:**
- When **Synth Mode** is ON in settings, every `/v1/chat/completions` call auto-runs the synth flow
- **Streaming**: The synth model's response streams token-by-token (drafts are gathered internally first)
- **Non-streaming**: Response includes `"fusion_synth"` metadata with individual draft responses

#### Timeouts & long silent windows

In synth mode there is no synth output to stream until **every draft has finished** — with large local models that window can run to minutes (a cold model load alone can add 30–60+ seconds). Fusion keeps the connection alive through it: streaming responses emit an SSE comment heartbeat (`: heartbeat`) every 10 seconds of silence, which SSE parsers ignore, so idle timeouts in clients and reverse proxies don't drop the stream. Slots with **Tools** enabled stretch that window further — budget roughly `tools.max_iterations × slot_timeout` extra per tooled slot in the worst case.

Recommended client/config settings for long panel runs:

- **OpenCode (and similar agent tools)** — raise the per-provider timeout in its JSON config generously (e.g. `600000` ms) for the Fusion provider. Heartbeats reset *idle* timers, but a total-request timeout still needs headroom for the full draft + synthesis run — and in agentic use that run happens on **every** tool-loop step. With synth mode on, client tool calling is fully supported (see [Agentic tool calling on /v1](#agentic-tool-calling-on-v1)).
- **Ollama** — set `keep_alive` (e.g. `OLLAMA_KEEP_ALIVE=1h`, or per-model) so panel models stay resident between requests. Without it, a panel can pay a cold-load penalty on several slots at once.
- **Fusion `slot_timeout`** (default `300` s) — caps each draft. A draft that hits the cap doesn't fail the request; its timeout message is passed to the synthesizer in place of a draft. If your slowest slot legitimately needs longer (big model + long thinking), raise `slot_timeout` in Settings or via `PUT /api/config`.
- **Reverse proxies** — the heartbeat keeps idle-read timeouts happy, but check any hard total-response limits (e.g. Cloudflare's 100 s default applies to the *first byte*, which heartbeats satisfy).

**Response (synth mode off):**
```json
{
  "id": "fusion-chat-1234567890",
  "object": "chat.completion",
  "model": "openai/gpt-4o",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "..."}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
}
```

**Response (synth mode on):**
```json
{
  "id": "fusion-synth-1234567890",
  "object": "chat.completion",
  "model": "deepseek/deepseek-v4-pro",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "..."}, "finish_reason": "stop"}],
  "usage": {...},
  "fusion_synth": {
    "synth_model": "deepseek/deepseek-v4-pro",
    "synth_slot": 4,
    "responses": { "Slot 0 (...)": {"content": "...", "model": "...", "error": null} }
  }
}
```

## Configuration

![Settings dashboard with Connections, Synthesis, and Tools cards](docs/settings.png)
*The Settings dashboard: connections, synthesis, and fact-checking tools as separate cards.*

Config is stored at `~/.fusion_app/config.json` and auto-saved from the UI.

| Field | Default | Description |
|---|---|---|
| `openrouter_key` | `""` | OpenRouter API key (falls back to the `OPENROUTER_API_KEY` env var) |
| `ollama_base_url` | `http://localhost:11434` | Default Ollama server URL (must be an `http(s)` URL) |
| `private_api_key` | `""` | API key for authenticating `/api/*` and `/v1/*` requests (empty = open access, loopback only) |
| `synth_mode` | `false` | When true, every `/api/chat` and `/v1/chat/completions` auto-runs the synth |
| `synth_slot` | `-1` | Slot index (0-4) to use as synthesizer, or -1 to disable |
| `synth_system_prompt` | *(built-in)* | System prompt for the synthesizer model (customizable) |
| `synth_answer_only` | `false` | Synth sees only each draft's extracted final answer (its `Answer: X` line) instead of the full draft text, so no draft's reasoning can sway it |
| `slot_timeout` | `300` | Max seconds to wait for a single slot's non-streaming response |
| `slots[0..4].provider` | varies | `"openrouter"`, `"ollama"`, or `"openai"` (any OpenAI-compatible `/v1` endpoint, set via `base_url_override`) |
| `slots[0..4].model` | varies | Model identifier |
| `slots[0..4].enabled` | varies | Whether this slot is active |
| `slots[0..4].base_url_override` | `null` | Override URL for this slot (e.g. a specific Ollama node IP, or the `/v1` base URL of an OpenAI-compatible server) |
| `slots[0..4].num_ctx` | `null` | Context window (tokens) requested from Ollama for this slot; `null` = the model's Ollama default. Ollama only |
| `slots[0..4].tools_enabled` | `false` | Let this slot call the built-in fact-checking tools (see **Tools**) |
| `tools.context7_enabled` | `true` | Offer the Context7 documentation-lookup tools |
| `tools.context7_api_key` | `""` | Optional Context7 key (`ctx7sk-…`) — raises rate limits |
| `tools.web_enabled` | `true` | Offer the `web_search` / `web_fetch` tools |
| `tools.web_search_backend` | `duckduckgo` | `duckduckgo` (keyless), `searxng`, `brave`, or `tavily` |
| `tools.searxng_base_url` | `""` | Base URL of a self-hosted SearXNG instance |
| `tools.brave_api_key` / `tools.tavily_api_key` | `""` | Keys for the paid search backends |
| `tools.web_fetch_max_chars` | `8000` | Truncate fetched page text / doc dumps to this length |
| `tools.allow_private_networks` | `false` | Allow `web_fetch` to reach LAN/loopback hosts (SSRF guard — leave off) |
| `tools.max_iterations` | `5` | Max tool-call rounds per request |
| `tools.tool_timeout` | `30` | Seconds allowed per single tool execution |

## Tools (server-side fact-checking)

Models repeat stale training knowledge — deprecated CDN paths, removed APIs,
old loading patterns — and a synthesizer without tools is *structurally unable*
to verify a draft's claims. With tools enabled on a slot (intended: the synth
slot, via slot card → Advanced → 🔧 Tools), that slot runs an agentic loop and
can check claims against live sources before answering:

- **`resolve_library` / `get_library_docs`** — current library documentation
  via [Context7](https://context7.com). Keyless; an API key raises rate limits.
- **`web_search`** — pluggable backend (DuckDuckGo keyless by default; SearXNG
  recommended for heavy use).
- **`web_fetch`** — GET a page and extract readable text, or `mode="head"` to
  settle "does this CDN URL actually resolve?" with one call.

How it behaves:

- **Default off.** With every slot's `tools_enabled` false, behavior is
  byte-identical to previous releases.
- **The checkbox is the only switch.** A tools-enabled slot runs the tool
  loop on *every* path — Send, Stream, Synthesize, and `/v1` — draft slots
  included. Best answer over speed: each tooled slot's run gets slower by up
  to its tool budget, and the panel waits for the slowest draft before
  synthesis starts.
- When active, a fact-checking instruction is appended to the slot's system
  prompt **at runtime** — your customized `synth_system_prompt` is untouched.
- The tool loop is non-streaming. On streaming paths a tooled slot shows its
  tool calls live (collapsible **🔧 Tool calls** trace in the slot's panel,
  and above the synth output for the synth turn); its text then arrives in
  one piece (not re-generated token-by-token — that would double latency on
  large local models).
- Timeouts: each model call in the loop gets the usual slot timeout, each tool
  execution gets `tool_timeout`, and the loop is capped by `max_iterations` —
  worst case a tool-enabled request takes roughly
  `max_iterations × slot_timeout` longer. Budget for that in client timeouts.
- A model without tool support (Ollama 400s on the request) is retried once
  without tools and the response carries a warning badge — no crash, plain
  answer.
- Non-streaming `/v1` responses include the trace at
  `fusion_synth.tool_trace`. Client-supplied OpenAI `tools` on `/v1` are a
  separate layer (see [Agentic tool calling on /v1](#agentic-tool-calling-on-v1)):
  with synth mode on they run the agentic flow; when a request carries client
  tools, the synth turn uses those *instead of* the internal fact-check tools
  (client tools win). Draft slots keep their internal tools either way.
- **SSRF guard:** `web_fetch` refuses URLs (and redirect hops) that resolve to
  loopback, RFC1918, link-local/metadata, or CGNAT ranges unless
  `allow_private_networks` is set. Only enable that if you understand the
  model can then probe your LAN.

The solve-first synth prompt example above is already tools-aware: its step 3
tells the model to verify external-state claims with tools when they're
available and to fall back to conservative, independently-known patterns when
they're not — so the same prompt works with the slot's Tools toggle on or off.

## Agentic tool calling on /v1

With **synth mode on**, `/v1/chat/completions` accepts OpenAI `tools` /
`tool_choice` and returns real `tool_calls`, so agentic clients (OpenCode,
Cline, OpenWebUI in native function-calling mode) can drive Fusion as a
fully agentic model — and **every turn of the tool loop gets the full fusion
treatment**, not just the first draft:

1. **Draft slots advise on every turn.** They never speak the tool protocol;
   they see a plain-text view of the conversation (tool calls and results
   flattened to prose, large results truncated to
   `tools.draft_tool_result_chars`) plus a text catalog of the client's
   tools, and each proposes the next action or a final answer.
2. **The synth model is the sole tool-caller.** It gets the native
   conversation (full history, real tool calls/results) plus the drafts
   block plus the client's tool specs, and either emits `tool_calls`
   (returned with `finish_reason: "tool_calls"`) or writes the final answer.
3. **The client runs the loop.** It executes the calls, appends the results,
   and re-sends the conversation; drafts re-deliberate with the new results
   visible. The contract is stateless — nothing is stored server-side.

Notes:
- **Client tools win**: when a request carries `tools`, the synth turn uses
  them instead of the internal fact-check tools. Draft slots keep their
  internal Tools toggle behavior regardless.
- Streaming requests run the turn non-streaming and emit the result as one
  delta (full `tool_calls` or the final text); SSE heartbeats cover the
  draft-gathering window.
- The synth slot's model must support native tool calling (check with
  `GET /api/models/ollama/capabilities?model=...` for Ollama models).
- `fusion_synth.agentic: true` plus the per-turn draft responses ride along
  in non-streaming responses for debugging.

## Benchmarking a panel

Fusion needs no special benchmark mode — any eval harness that can talk to an
OpenAI-compatible endpoint can score a panel by pointing it at
`POST /v1/chat/completions` (model name is ignored; the configured slots
answer). Things learned running GPQA Diamond against a three-model panel:

- **Turn Tools off on every slot.** Published benchmark numbers are
  closed-book. A slot with Tools enabled can web-search its way to an
  answer, which inflates scores and adds minutes per question.
- **Configure the panel first, then run.** Slot config applies instantly
  (`PUT /api/config` or the UI), so changing models mid-run silently mixes
  setups. Tag each run with the panel it measured. Check with
  `GET /api/config` that the models you picked actually saved.
- **Put the answer-format instruction in the user message**, e.g. *"end
  with a single line `Answer: <letter>`"*. In synth mode the synthesizer
  sees only the last user message plus the drafts — a `system` message is
  not forwarded to the synth turn.
- **Reasoning models are stripped automatically.** Non-streaming responses
  have `<think>…</think>` blocks (and bare leading `…</think>` blocks)
  removed before drafts reach the synthesizer and before the answer is
  returned, so an extractor sees only the final text. Streamed output is not
  stripped.
- **Budget time generously.** Drafts run in parallel, then synthesis — so a
  question costs roughly *slowest draft + synth*. With 30B-class local
  models and long reasoning, expect 3–10 minutes per hard question. Raise
  `slot_timeout` (Settings, or `PUT /api/config {"slot_timeout": 1800}`);
  the Ollama HTTP backstop is 2400 s. Give the harness's own client timeout
  room for both stages combined.
- **Count errors.** A slot that times out returns its timeout message to the
  synthesizer in place of a draft; if the synth slot itself times out the
  request returns **502**. Treat those rows as unanswered — they cluster on
  the hardest questions, so "accuracy on completed rows" reads high.
- **Use `fusion_synth` for diagnosis.** Non-streaming synth responses carry
  every draft's content, error, and metrics, which tells you *which* slot is
  timing out or dragging the panel.

Minimal runner shape (Python, `httpx`):

```python
body = {"model": "fusion-panel", "stream": False,
        "messages": [{"role": "user", "content": prompt}]}
r = httpx.post("http://localhost:8002/v1/chat/completions", json=body, timeout=4000)
answer = r.json()["choices"][0]["message"]["content"]   # already think-stripped
```

## Race tab

The **Race** tab sends one prompt to every enabled slot and shows them
racing side by side. Synthesis is not involved, and built-in tools are off
for the race so every slot streams directly.

![The Race tab after a finished run: three lanes, tokens-per-second and cumulative-token charts, scoreboard, and saved runs](docs/race.png)
*A finished race across three self-hosted OpenAI-compatible endpoints.*

**Start race** saves the current slot settings first, same as the Panel's
send buttons.

- **One lane per slot**: live status (waiting, thinking, answering, done
  with finish place, error), tok/s with a sparkline, TTFT, elapsed time,
  token count, a thinking-vs-answer split bar, and the streamed text.
- **Thinking capture**: a reasoning model's thinking is streamed
  separately from its answer and shown dimmed ahead of the answer text.
  The Panel tab's **Stream** view shows draft thinking the same way.
- **Charts and scoreboard**: tokens/sec over time, cumulative tokens with
  a marker where each slot switched from thinking to answering, and a
  scoreboard (TTFT, think/answer speed, think/answer tokens, time to
  answer, total) with the best value per column highlighted.
- **Record and replay**: every race is saved with per-chunk timestamps
  under `~/.fusion_app/races/`. **Saved runs** lists them; replay any run
  at 1x, 4x, or 16x through the same view, or delete it.

Estimates: while a race runs, counts are stream chunks (one streamed piece
of text per unit), which only approximate tokens, so they are shown with a
leading `~`. When a slot finishes, its exact output-token total from the
runtime replaces the estimate. If the runtime also reports reasoning tokens,
the thinking/answer split is exact; otherwise it is scaled from the chunk
ratio and keeps the `~` (hover for "estimated from stream chunks"). The
two charts always plot chunk counts.

## API Endpoints

All endpoints except `/health` and the UI require `Authorization: Bearer <private_api_key>` once a private key is set. The dashboard prompts for the key on first use and remembers it in the browser.

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `GET` | `/api/config` | Get full panel config + masked keys |
| `PUT` | `/api/config` | Update config (keys, slots, models, synth, auth) |
| `POST` | `/api/chat` | Send prompt (all slots, single slot, or auto-synth) |
| `POST` | `/api/chat/stream` | SSE streaming from all enabled slots (+ synth if enabled) |
| `POST` | `/api/synth` | Send prompt to all slots, then synth merges them |
| `POST` | `/api/race/stream` | SSE race across all enabled slots (thinking + answer chunks with timestamps); recorded on finish |
| `GET` | `/api/races` | List saved races, newest first |
| `GET` | `/api/races/{id}` | One saved race with its full event log (for replay) |
| `DELETE` | `/api/races/{id}` | Delete a saved race |
| `GET` | `/api/models/openrouter` | List OpenRouter models |
| `GET` | `/api/models/ollama` | List Ollama models (`?base_url=` targets a specific node) |
| `GET` | `/api/models/openai` | List models on an OpenAI-compatible server (`?base_url=` is its `/v1` URL) |
| `GET` | `/api/models/ollama/capabilities` | Tool-capability check for one model (`?model=`, `?base_url=`) |
| `GET` | `/api/prompt/addenda` | Read-only runtime prompt addenda + default synth prompt |
| `GET` | `/v1/models` | OpenAI-compatible model listing (`fusion-panel`) |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat (streaming, synth mode, client tools in synth mode) |
| `GET` | `/docs` | Interactive OpenAPI documentation |

## Security Notes

- The server binds to `127.0.0.1` by default. It **refuses** to bind to any other address (e.g. `--host 0.0.0.0`) unless a private API key is configured or `--insecure` is passed.
- When a private API key is set, **every** `/api/*` and `/v1/*` endpoint requires it as a Bearer token — including config reads/writes and chat.
- Slot `base_url_override` and `ollama_base_url` must be `http(s)` URLs. Only point slots at hosts you trust; the server forwards prompts to them and returns their responses.
- `~/.fusion_app/config.json` stores keys in plaintext and is written with `0600` permissions. A corrupt config file is backed up to `config.json.bak` instead of being silently replaced.
- On `/v1/chat/completions`, upstream provider failures return an OpenAI-style error object with HTTP 502 (not a 200 with error text).
- The `web_fetch` tool refuses URLs — including every redirect hop — whose host resolves to loopback, RFC1918, link-local/metadata, or CGNAT ranges unless `tools.allow_private_networks` is enabled. Tool API keys (Context7/Brave/Tavily) are masked in `GET /api/config` like all other keys.

## Limitations & Notes

- **Client tool calling requires synth mode.** With synth mode OFF, `/v1/chat/completions` stays text-only: a `tools`/`tool_choice` array is ignored and responses always close with `finish_reason: "stop"`. Single-slot agentic use has no fusion value — point the client at the model directly instead. With synth mode ON, client tool calling is fully supported; see [Agentic tool calling on /v1](#agentic-tool-calling-on-v1).
- **Agentic latency multiplies.** Every step of a client's tool loop runs the full panel (N parallel drafts + 1 synth call). Best-answer-over-speed by design — budget client timeouts for `steps × (draft + synth)` on local models.
- **Reasoning models with small `max_tokens`.** A synth model that spends heavily on reasoning tokens can exhaust a small `max_tokens` budget before emitting any answer text, returning empty content. Give reasoning-heavy synth models generous token budgets.
- **Single process.** The server runs as a single process (there is no `--workers` option). Slot configuration lives in process memory, so multiple workers would serve stale config after a settings change. This is not a practical limit — requests are async and the bottleneck is model inference, not the web server.
- **Prompt-compression middleware.** If you route this app through prompt-compression or context-reduction middleware, exempt the Synthesizer stage: synthesis quality depends on the synth model seeing the other slots' full drafts, and lossy compression of those drafts degrades the merged answer silently. Compressing multi-turn *history* upstream is fine (and saves tokens × number of slots).

## Running Tests

```bash
pip install -r requirements-dev.txt
python3 -m pytest tests/ -v
```

Tests are fully offline — upstream HTTP calls are mocked with `respx`.

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) (optional — only if using local models)
- OpenRouter API key (optional — only if using cloud models, or set `OPENROUTER_API_KEY`)
- `ddgs` + `trafilatura` (optional — only for the web tools; if missing, those tools simply report unavailable)

## License

MIT — see [LICENSE](LICENSE)
