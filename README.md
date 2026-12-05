# Fusion App — Race, Compare, and Fuse LLMs

Race up to five LLMs side by side, compare their answers, or merge them into one, from a self-hosted dashboard that also works as a single OpenAI-compatible model.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)

![Replay of a recorded three-model race in the Race tab: three lanes stream thinking and answer text side by side, each model's status flips from thinking to answering to done, and the tokens-per-second and cumulative-token charts draw in real time (shown at 4x)](docs/race.gif)

Fusion App gives you five model slots. Each slot can point at a local [Ollama](https://ollama.com) model, any OpenAI-compatible server (llama.cpp `llama-server`, vLLM), or a cloud model on [OpenRouter](https://openrouter.ai), and the slots can live on different machines. FastAPI backend, vanilla JS frontend, no build step.

## Three ways to use it

- **Race**: send one prompt to every enabled slot and watch them stream side by side, with live tokens per second, thinking versus answer tokens, charts, and a scoreboard. Every race is recorded and can be replayed.
- **Compare**: send one prompt to every model at once and read the answers side by side. Useful for checking a new local model against ones you trust, or cloud against local.
- **Synthesize**: designate one slot as the **Synthesizer**. It reads the other models' drafts and writes a single, corrected answer (the [Mixture-of-Agents](https://arxiv.org/abs/2406.04692) pattern, self-hosted).

## Why use it

- **Find out which model is actually fastest on your hardware.** Every response is measured: time to first token, tokens per second, and token counts. Ollama numbers come from the runtime itself, not estimates.
- **See how much each model thinks before it answers.** Reasoning streams separately from the answer, and the Race scoreboard splits think tokens from answer tokens (exact when the runtime reports reasoning tokens, otherwise estimated and marked `~`).
- **Record a race and replay it later** at 1x, 4x, or 16x, with the original per-chunk timing.
- **Use the whole panel as one model** from Open WebUI, OpenCode, any OpenAI SDK, or your own scripts, via `/v1/chat/completions`.
- **Keep it on your machine.** No account or sign-up. Config and saved races are plain JSON files under `~/.fusion_app/`. Mix Ollama, OpenAI-compatible servers, and OpenRouter in one panel, spread across as many machines as you have.

## Quick Start

Requires **Python 3.10+** and at least one model source: a local [Ollama](https://ollama.com) install, an OpenAI-compatible server such as `llama-server` or vLLM, or an [OpenRouter](https://openrouter.ai) API key.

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

## Contents

- [Race](#race) · [Compare and Synthesize](#compare-and-synthesize) · [Does a panel beat a single model?](#does-a-panel-beat-a-single-model) · [Use it from your tools](#use-it-from-your-tools) · [Features](#features)
- Reference: [Usage](#usage) · [Synthesizer](#synthesizer) · [Multi-node setup](#multi-node-setup) · [OpenAI-compatible integration](#openai-compatible-integration) · [Configuration](#configuration) · [Tools](#tools-server-side-fact-checking) · [Agentic tool calling on /v1](#agentic-tool-calling-on-v1) · [Benchmarking a panel](#benchmarking-a-panel) · [API Endpoints](#api-endpoints) · [Security Notes](#security-notes) · [Limitations & Notes](#limitations--notes) · [Running Tests](#running-tests) · [Requirements](#requirements) · [Project Structure](#project-structure)

## Race

The **Race** tab sends one prompt to every enabled slot (the synth slot included, as a plain racer) and shows them racing side by side. Synthesis is not involved, and built-in tools are off for the race so every slot streams directly. **Start race** saves the current slot settings first, same as the Panel's send buttons.

![The Race tab after a finished run: three lanes, tokens-per-second and cumulative-token charts, scoreboard, and saved runs](docs/race.png)
*A finished race across three self-hosted OpenAI-compatible endpoints.*

- **One lane per slot**: live status (waiting, thinking, answering, done with finish place, error), tok/s with a sparkline, TTFT, elapsed time, token count, a thinking-vs-answer split bar, and the streamed text.
- **Thinking capture**: a reasoning model's thinking (a separate reasoning channel, or inline `<think>` tags) is streamed separately from its answer and shown dimmed ahead of the answer text. The Panel tab's **Stream** view shows draft thinking the same way.
- **Charts and scoreboard**: tokens/sec over time, cumulative tokens with a marker where each slot switched from thinking to answering, and a scoreboard (TTFT, think/answer speed, think/answer tokens, time to answer, total) with the best value per column highlighted.
- **Record and replay**: every completed race is saved with per-chunk timestamps under `~/.fusion_app/races/`. **Saved runs** lists them; replay any run at 1x, 4x, or 16x through the same view, or delete it.

Estimates: while a race runs, counts are stream chunks (one streamed piece of text per unit), which only approximate tokens, so they are shown with a leading `~`. When a slot finishes, its exact output-token total from the runtime replaces the estimate. If the runtime also reports reasoning tokens, the thinking/answer split is exact; otherwise it is scaled from the chunk ratio and keeps the `~` (hover for "estimated from stream chunks"). The two charts always plot chunk counts.

## Compare and Synthesize

The **Panel** tab is where you compare and synthesize. Type a prompt and click **Send to All** or **Stream** to see every enabled slot's answer side by side, each with its latency and benchmark metrics (TTFT, tokens/sec, token counts where available), plus a comparison table for the run. Click **Synthesize** to have the synth slot merge the drafts into one answer, shown in the **Synthesized Output** panel below the slot responses.

![The Panel view with three slots configured across OpenRouter and two Ollama nodes](docs/home.png)
*The Panel: an OpenRouter synth slot plus two Ollama models on different machines, each with fact-checking tools enabled.*

The synthesizer's behavior is set by its system prompt, which you edit in the **Synth Prompt** tab. A solve-first prompt, an answer-only mode for benchmark-style questions, and per-slot fact-checking tools are covered in the [Synthesizer](#synthesizer) and [Tools](#tools-server-side-fact-checking) reference below.

## Does a panel beat a single model?

Maybe. Here is what one test showed, including its limits.

**Setup.** GPQA Diamond (198 questions), closed-book: tools off on every slot. The panel was two draft models, `ornith-1.5:35b` and `muse-glimmer:30b`, with `qwen3.8:27b` as the synthesizer using a solve-first synth prompt. All three ran locally through Ollama.

**Result.** The run was stopped early, after 78 of the 198 questions. The panel answered 72 of those 78 correctly (92.3%), with 0 errors or timeouts. The median time per question was about 10 minutes.

**For context.** The models' published solo scores on the full benchmark, from their model cards, are 89.2 for each of the two stronger models and 83.5 for the third. The labs measured those with their own harness, averaged over 5 runs.

**What this does and does not show.**

- This is a partial run, 78 of 198 questions, so the sample is small.
- The 95% confidence interval on 72 of 78 is roughly ±6 points. That range overlaps the 89.2 solo scores, so this result does not prove the panel beats its best member.
- The solo numbers come from a different harness, so the comparison is not apples to apples.
- It was one run.

**Where it went wrong.** Of the 6 misses, two were questions where both drafts agreed on the same wrong answer and the synthesizer followed them. Two more were questions where one draft had the right answer and the synthesizer sided with the other one. That pattern is why the `synth_answer_only` option exists: it shows the synthesizer only each draft's final answer, so no draft's reasoning can sway it.

Treat this as a promising early result, not a proven claim. To run it yourself, point any OpenAI-compatible eval harness at `/v1/chat/completions` and follow [Benchmarking a panel](#benchmarking-a-panel).

## Use it from your tools

Fusion App exposes an OpenAI-compatible API at `/v1/chat/completions` and advertises itself as one model named **`fusion-panel`**. With synth mode on, every request fans out to all enabled slots and returns the synthesized answer; with it off, the first enabled slot answers.

| Integration | How to connect |
|---|---|
| **Open WebUI** | Add an OpenAI API connection pointing at `http://<fusion-host>:8000/v1`; `fusion-panel` appears in the model dropdown |
| **OpenCode / agent tools** | Point the tool at `POST /v1/chat/completions` with `model: "fusion-panel"`. With synth mode on, client tool calling works and every tool-loop step runs the full panel |
| **Any OpenAI SDK** | Set `base_url` to `http://localhost:8000/v1` and `api_key` to your private key (if set) |
| **Custom scripts** | `requests.post("http://localhost:8000/v1/chat/completions", json={"messages": [...]})` |

![fusion-panel selected as a model in Open WebUI](docs/openwebui.jpg)

Step-by-step setup, streaming behavior, and timeouts are in [OpenAI-compatible integration](#openai-compatible-integration) and [Agentic tool calling on /v1](#agentic-tool-calling-on-v1). The dashboard's **Instructions** tab covers Open WebUI, OpenCode, and AnythingLLM setup.

## Features

### Models and providers

- **5 model slots**, each independently configured with any model from Ollama, an OpenAI-compatible server, or OpenRouter
- **Ollama** for local models on one or many machines
- **Any OpenAI-compatible server**: point a slot at `llama-server`, vLLM, or any other self-hosted `/v1` endpoint (provider **OpenAI-compatible** plus a URL override); no API key needed
- **OpenRouter** for its catalog of cloud models (GPT, Claude, Gemini, Llama, DeepSeek, and more)
- **Per-slot URL override** to point individual slots at different Ollama nodes or OpenAI-compatible servers on your network
- **Model discovery**: fetch available models from any provider with one click

### Race, compare, synthesize

- **Race tab**: one prompt, every enabled slot racing side by side with live tok/s, thinking vs answer tokens, charts, and record/replay of every run (see [Race](#race))
- **Thinking capture**: a reasoning model's thinking streams separately from its answer and shows dimmed in the Race and Panel views; the synthesizer never sees it
- **Benchmark metrics**: TTFT, tokens/sec, and token counts on every response, with a side-by-side comparison table per run; Ollama numbers come from the runtime itself, never estimated
- **Parallel inference**: your prompt goes to all enabled slots at once
- **Streaming (SSE)**: token-by-token streaming to the UI and API consumers
- **Synthesizer**: one slot merges the other models' drafts into a single answer; its output streams token-by-token, including through `/v1/chat/completions`
- **Custom synth prompt**, edited in its own tab, with the server's runtime addenda shown read-only
- **Answer-only synthesis** (`synth_answer_only`): the synthesizer sees only each draft's final `Answer: X` line, for benchmark-style prompts
- **Built-in fact-checking tools**, opt-in per slot: current library docs (Context7), web search, and URL fetch/HEAD checks let a model verify versions, APIs, and CDN paths against live sources before answering (see [Tools](#tools-server-side-fact-checking))

### Integration and API

- **OpenAI-compatible API**: use the whole panel as a single model from Open WebUI, OpenCode, any OpenAI SDK, or custom scripts
- **Agentic tool calling**: with synth mode on, `/v1` accepts client `tools` and every turn of the tool loop runs the full panel (see [Agentic tool calling on /v1](#agentic-tool-calling-on-v1))
- **REST API**: every feature exposed over HTTP, with interactive OpenAPI docs at `/docs`
- **"Solar Forge" dashboard**: a solarized-light web UI with five views: Panel, Race, Settings, Synth Prompt, and built-in Instructions covering Open WebUI, OpenCode, and AnythingLLM setup

### Security and storage

- **Persistent config** in `~/.fusion_app/config.json` (file mode `0600`); API keys are masked whenever the API returns config
- **Saved races** as one JSON file per race in `~/.fusion_app/races/`
- **Private API key**: one key secures **all** `/api/*` and `/v1/*` endpoints; the server refuses to bind to a non-loopback address without one (override with `--insecure`)
- **SSRF guard** on the `web_fetch` tool, on by default

---

# Reference

## Usage

### Web Dashboard

1. Start the server: `python3 main.py`
2. Open `http://localhost:8000` in your browser
3. (Optional) Click **Settings** to:
   - Add your OpenRouter API key
   - Change the Ollama base URL
   - Set a **Synth Model Slot** to merge other model responses into one answer
   - Toggle **Synth Mode (auto)** to run the synthesizer automatically on every chat
   - Toggle **Answer-Only Drafts** and set the **Slot Timeout**
   - Set a **Private API Key** to secure the `/api/*` and `/v1/*` endpoints (required before exposing the server beyond localhost)
4. (Optional) Open the **Synth Prompt** tab to customize how responses are merged
5. Toggle slots on/off, select providers, and pick models
6. Optionally open a slot's **Advanced** section to set a URL override (a different Ollama node, or an OpenAI-compatible server's `/v1` URL), a per-slot timeout, an Ollama context window, or **Tools**
7. Type a prompt and click **Send to All**, **Stream**, or **Synthesize**. Each send saves the current slot settings first, so what the cards show is what runs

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

# List models on an OpenAI-compatible server (pass its /v1 base URL)
curl "http://localhost:8000/api/models/openai?base_url=http://192.168.1.20:8080/v1"
```

#### Health

```bash
curl http://localhost:8000/health
```

## Synthesizer

The synthesizer uses one model to merge the responses from all other models into a single answer.

**How to set it up:**
1. Open the dashboard at `http://localhost:8000`
2. Click **Settings** and find the **Synth Model Slot** dropdown
3. Choose which slot (0-4) will act as the synthesizer
4. Make sure that slot has a capable model configured (e.g. `deepseek/deepseek-v4-pro`, `gpt-4o`, `anthropic/claude-sonnet-4.5`)
5. Make sure at least one other slot is enabled with a model
6. Type a prompt and click the **Synthesize** button

**How it works:**
1. The prompt is sent to all **enabled non-synth** slots in parallel
2. All responses are collected and combined into a meta-prompt
3. The meta-prompt is sent to the synth model with the synth system prompt. The default prompt tells it to:
   - Identify the strongest reasoning and most accurate content from each draft
   - Fix any bugs, hallucinations, or errors
   - Merge the best elements into a single, clean, definitive answer
4. The synthesized response appears in the **Synthesized Output** panel below the slot responses

**Answer-only mode:** with `synth_answer_only` on (Settings → **Answer-Only Drafts**), the synthesizer sees only each draft's extracted final answer (its last `Answer: X` line, or its last non-empty line if there is none) instead of the full draft text, so no draft's reasoning can sway it. It is meant for benchmark-style prompts that end with an `Answer:` line.

**Custom synth prompt:**
You can customize the synthesizer's behavior in the **Synth Prompt** tab: a dedicated editor with a live character/token count, a reset-to-default button, and a read-only view of the addenda the server appends at runtime.

![The Synth Prompt tab with the editor and runtime addenda](docs/sys-prompt.png)
*The Synth Prompt tab: your prompt on top, what the server appends at runtime below, so the effective prompt is never a mystery.*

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
appends its own short fact-checking instruction at runtime. That is redundant
with step 3 but consistent, which is harmless.

Note: solve-first synthesis spends more time thinking before the first output token.
The SSE heartbeats (see [Timeouts & long silent windows](#timeouts--long-silent-windows)) keep the stream alive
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

The synth endpoint returns (abbreviated; each response also carries `error`, `usage`, `warning`, `tool_trace`, and `metrics`):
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

## Multi-node setup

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

Each slot talks to its own Ollama node independently. Ollama slots without `base_url_override` fall back to the global `ollama_base_url`. For an OpenAI-compatible server (`"provider": "openai"`), `base_url_override` is required and must be the full base URL including `/v1`, e.g. `http://192.168.1.20:8080/v1`.

## OpenAI-compatible integration

Fusion App exposes an **OpenAI-compatible API** at `/v1/chat/completions` and advertises itself as a single model named **`fusion-panel`** at `/v1/models`, so any tool that speaks the OpenAI protocol can treat your whole panel as one model. The `model` field in requests is ignored; the configured slots answer.

#### Using the panel from Open WebUI

1. If Open WebUI runs on a **different machine**, Fusion must listen beyond localhost. Set a **Private API Key** in Settings first (the server refuses non-loopback binds without one), then restart with `python3 main.py --host 0.0.0.0`.
2. In Open WebUI: **Admin Panel → Settings → Connections → OpenAI API**, add a connection:
   - **URL**: `http://<fusion-host>:8000/v1`
   - **Key**: your Fusion private API key (anything non-empty if you didn't set one)
3. Select **`fusion-panel`** in the model dropdown of any chat.

With **Synth mode ON**, every message you send from Open WebUI fans out to all enabled slots and streams back the synthesized answer. With it off, replies come from the first enabled slot only; the side-by-side view is a dashboard feature.

#### Requests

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

# Streaming (works with synth mode: synth output streams token-by-token)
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
- When **Synth Mode** is ON in settings, every `/v1/chat/completions` call runs the synth flow
- **Streaming**: drafts are gathered internally (non-streaming) first, then the synth model's response streams token-by-token. If the synth slot has **Tools** enabled, its answer arrives as one piece after the tool loop
- **Non-streaming**: the response includes `"fusion_synth"` metadata with the individual draft responses
- **Thinking on `/v1` streams**: `/v1` does not emit thinking events. Reasoning a provider sends on a separate channel (Ollama `thinking`, `reasoning_content` / `reasoning`) is dropped, but inline `<think>` tags inside the content stream are passed through unstripped. Non-streaming `/v1` responses have `<think>` blocks removed

#### Timeouts & long silent windows

In synth mode there is no synth output to stream until **every draft has finished**. With large local models that window can run to minutes (a cold model load alone can add 30–60+ seconds). Fusion keeps the connection alive through it: streaming responses emit an SSE comment heartbeat (`: heartbeat`) every 10 seconds of silence, which SSE parsers ignore, so idle timeouts in clients and reverse proxies don't drop the stream. Slots with **Tools** enabled stretch that window further; budget roughly `tools.max_iterations × slot_timeout` extra per tooled slot in the worst case.

Recommended client/config settings for long panel runs:

- **OpenCode (and similar agent tools)**: raise the per-provider timeout in its JSON config generously (e.g. `600000` ms) for the Fusion provider. Heartbeats reset *idle* timers, but a total-request timeout still needs headroom for the full draft + synthesis run, and in agentic use that run happens on **every** tool-loop step. With synth mode on, client tool calling is fully supported (see [Agentic tool calling on /v1](#agentic-tool-calling-on-v1)).
- **Ollama**: set `keep_alive` (e.g. `OLLAMA_KEEP_ALIVE=1h`, or per-model) so panel models stay resident between requests. Without it, a panel can pay a cold-load penalty on several slots at once.
- **Fusion `slot_timeout`** (default `300` s): caps each non-streaming draft and synth call. A draft that hits the cap doesn't fail the request; its timeout message is passed to the synthesizer in place of a draft. If your slowest slot legitimately needs longer (big model + long thinking), raise `slot_timeout` in Settings or via `PUT /api/config`, or set a per-slot `timeout` under the slot's **Advanced** section.
- **Reverse proxies**: the heartbeat keeps idle-read timeouts happy, but check any hard total-response limits (e.g. Cloudflare's 100 s default applies to the *first byte*, which heartbeats satisfy).

**Response (synth mode off):**
```json
{
  "id": "fusion-chat-3f9a1c2b7d4e",
  "object": "chat.completion",
  "created": 1764950400,
  "model": "openai/gpt-4o",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "..."}, "finish_reason": "stop"}],
  "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
}
```

**Response (synth mode on):**
```json
{
  "id": "fusion-synth-8b21e0d94c7a",
  "object": "chat.completion",
  "created": 1764950400,
  "model": "deepseek/deepseek-v4-pro",
  "choices": [{"index": 0, "message": {"role": "assistant", "content": "..."}, "finish_reason": "stop"}],
  "usage": {...},
  "fusion_synth": {
    "synth_model": "deepseek/deepseek-v4-pro",
    "synth_slot": 4,
    "responses": { "Slot 0 (...)": {"content": "...", "model": "...", "error": null, "metrics": {...}} },
    "tool_trace": [],
    "warning": null,
    "metrics": {...}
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
| `synth_mode` | `false` | When true, `/api/chat`, `/api/chat/stream`, and `/v1/chat/completions` run the synth automatically |
| `synth_slot` | `-1` | Slot index (0-4) to use as synthesizer, or -1 to disable |
| `synth_system_prompt` | *(built-in)* | System prompt for the synthesizer model (customizable) |
| `synth_answer_only` | `false` | Synth sees only each draft's extracted final answer (its `Answer: X` line) instead of the full draft text, so no draft's reasoning can sway it |
| `slot_timeout` | `300` | Max seconds to wait for a single slot's non-streaming response |
| `slots[0..4].provider` | varies | `"openrouter"`, `"ollama"`, or `"openai"` (any OpenAI-compatible `/v1` endpoint, set via `base_url_override`) |
| `slots[0..4].model` | varies | Model identifier |
| `slots[0..4].enabled` | varies | Whether this slot is active |
| `slots[0..4].base_url_override` | `null` | Override URL for this slot (e.g. a specific Ollama node IP, or the `/v1` base URL of an OpenAI-compatible server) |
| `slots[0..4].timeout` | `null` | Per-slot timeout (seconds) for non-streaming calls; `null` = use `slot_timeout` |
| `slots[0..4].num_ctx` | `null` | Context window (tokens) requested from Ollama for this slot; `null` = the model's Ollama default. Ollama only |
| `slots[0..4].tools_enabled` | `false` | Let this slot call the built-in fact-checking tools (see **Tools**) |
| `tools.context7_enabled` | `true` | Offer the Context7 documentation-lookup tools |
| `tools.context7_api_key` | `""` | Optional Context7 key (`ctx7sk-…`); raises rate limits |
| `tools.web_enabled` | `true` | Offer the `web_search` / `web_fetch` tools |
| `tools.web_search_backend` | `duckduckgo` | `duckduckgo` (keyless), `searxng`, `brave`, or `tavily` |
| `tools.searxng_base_url` | `""` | Base URL of a self-hosted SearXNG instance |
| `tools.brave_api_key` / `tools.tavily_api_key` | `""` | Keys for the paid search backends |
| `tools.web_fetch_max_chars` | `8000` | Truncate fetched page text / doc dumps to this length |
| `tools.allow_private_networks` | `false` | Allow `web_fetch` to reach LAN/loopback hosts (SSRF guard; leave off) |
| `tools.max_iterations` | `5` | Max tool-call rounds per request |
| `tools.tool_timeout` | `30` | Seconds allowed per single tool execution |
| `tools.draft_tool_result_chars` | `2000` | Agentic `/v1` only: truncate tool results to this length in the draft models' view (the synth model sees them in full) |

## Tools (server-side fact-checking)

Models repeat stale training knowledge (deprecated CDN paths, removed APIs,
old loading patterns), and a synthesizer without tools is *structurally unable*
to verify a draft's claims. With tools enabled on a slot (intended: the synth
slot, via slot card → Advanced → **Tools**), that slot runs an agentic loop and
can check claims against live sources before answering:

- **`resolve_library` / `get_library_docs`**: current library documentation
  via [Context7](https://context7.com). Keyless; an API key raises rate limits.
- **`web_search`**: pluggable backend (DuckDuckGo keyless by default; SearXNG
  recommended for heavy use).
- **`web_fetch`**: GET a page and extract readable text, or `mode="head"` to
  settle "does this CDN URL actually resolve?" with one call.

How it behaves:

- **Default off.** With every slot's `tools_enabled` false, no tool loop runs
  anywhere.
- **The checkbox is the only switch.** A tools-enabled slot runs the tool
  loop on *every* path (Send, Stream, Synthesize, and `/v1`), draft slots
  included. The exception is the Race tab, which always runs with tools off.
  Best answer over speed: each tooled slot's run gets slower by up
  to its tool budget, and the panel waits for the slowest draft before
  synthesis starts.
- When active, a fact-checking instruction is appended to the slot's system
  prompt **at runtime**; your customized `synth_system_prompt` is untouched.
- The tool loop is non-streaming. On streaming paths a tooled slot shows its
  tool calls live (a collapsible **Tool calls** trace in the slot's panel,
  and above the synth output for the synth turn); its text then arrives in
  one piece (not re-generated token-by-token, which would double latency on
  large local models).
- Timeouts: each model call in the loop gets the usual slot timeout, each tool
  execution gets `tool_timeout`, and the loop is capped by `max_iterations`.
  Worst case, a tool-enabled request takes roughly
  `max_iterations × slot_timeout` longer. Budget for that in client timeouts.
- An Ollama model without tool support (Ollama returns 400 on the request) is
  retried once without tools and the response carries a warning badge: no
  crash, plain answer.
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
they're not, so the same prompt works with the slot's Tools toggle on or off.

## Agentic tool calling on /v1

With **synth mode on**, `/v1/chat/completions` accepts OpenAI `tools` /
`tool_choice` and returns real `tool_calls`, so agentic clients (OpenCode,
Cline, Open WebUI in native function-calling mode) can drive Fusion as a
fully agentic model, and **every turn of the tool loop gets the full fusion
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
   visible. The contract is stateless: nothing is stored server-side.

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

Fusion needs no special benchmark mode. Any eval harness that can talk to an
OpenAI-compatible endpoint can score a panel by pointing it at
`POST /v1/chat/completions` (model name is ignored; the configured slots
answer). Things learned running GPQA Diamond against a three-model panel
(results in [Does a panel beat a single model?](#does-a-panel-beat-a-single-model)):

- **Turn Tools off on every slot.** Published benchmark numbers are
  closed-book. A slot with Tools enabled can web-search its way to an
  answer, which inflates scores and adds minutes per question.
- **Configure the panel first, then run.** Slot config applies instantly
  (`PUT /api/config` or the UI), so changing models mid-run silently mixes
  setups. Tag each run with the panel it measured. Check with
  `GET /api/config` that the models you picked actually saved.
- **Put the answer-format instruction in the user message**, e.g. *"end
  with a single line `Answer: <letter>`"*. In synth mode the synthesizer
  sees only the last user message plus the drafts; a `system` message is
  not forwarded to the synth turn. The same `Answer:` line is what
  `synth_answer_only` extracts.
- **Use non-streaming requests for scoring.** Non-streaming responses
  have `<think>…</think>` blocks (and bare leading `…</think>` blocks)
  removed before drafts reach the synthesizer and before the answer is
  returned, so an extractor sees only the final text. Streamed `/v1` output
  is not stripped: inline `<think>` tags in the content pass through as-is
  (separate-channel reasoning is dropped). On the dashboard's
  `/api/chat/stream` (draft slots) and `/api/race/stream`, thinking arrives
  as separate `thinking` events instead; a bare leading `…</think>` without an opening
  tag is not split there and shows as answer text.
- **Budget time generously.** Drafts run in parallel, then synthesis, so a
  question costs roughly *slowest draft + synth*. With 30B-class local
  models and long reasoning, expect 3–10 minutes per hard question. Raise
  `slot_timeout` (Settings, or `PUT /api/config {"slot_timeout": 1800}`);
  the Ollama and OpenAI-compatible HTTP backstop is 21600 s. Give the
  harness's own client timeout room for both stages combined.
- **Count errors.** A slot that times out returns its timeout message to the
  synthesizer in place of a draft; if the synth slot itself times out the
  request returns **502**. Treat those rows as unanswered: they cluster on
  the hardest questions, so "accuracy on completed rows" reads high.
- **Use `fusion_synth` for diagnosis.** Non-streaming synth responses carry
  every draft's content, error, and metrics, which tells you *which* slot is
  timing out or dragging the panel.

Minimal runner shape (Python, `httpx`):

```python
body = {"model": "fusion-panel", "stream": False,
        "messages": [{"role": "user", "content": prompt}]}
r = httpx.post("http://localhost:8000/v1/chat/completions", json=body, timeout=4000)
answer = r.json()["choices"][0]["message"]["content"]   # already think-stripped
```

## API Endpoints

All endpoints except `/health` and the UI require `Authorization: Bearer <private_api_key>` once a private key is set. The dashboard prompts for the key on first use and remembers it in the browser.

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `GET` | `/api/config` | Get full panel config + masked keys |
| `PUT` | `/api/config` | Update config (keys, slots, models, synth, auth) |
| `POST` | `/api/chat` | Send prompt (all slots, single slot, or auto-synth) |
| `POST` | `/api/chat/stream` | SSE streaming from all enabled slots (+ synth if enabled); draft thinking arrives as separate `thinking` events |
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
- When a private API key is set, **every** `/api/*` and `/v1/*` endpoint requires it as a Bearer token, including config reads/writes and chat.
- Slot `base_url_override` and `ollama_base_url` must be `http(s)` URLs. Only point slots at hosts you trust; the server forwards prompts to them and returns their responses.
- `~/.fusion_app/config.json` stores keys in plaintext and is written with `0600` permissions. A corrupt config file is backed up to `config.json.bak` instead of being silently replaced.
- Saved races in `~/.fusion_app/races/` contain the prompt and every model's full output. Race ids from URLs are validated against a strict pattern before any file access.
- On `/v1/chat/completions`, upstream provider failures return an OpenAI-style error object with HTTP 502 (not a 200 with error text).
- The `web_fetch` tool refuses URLs (including every redirect hop) whose host resolves to loopback, RFC1918, link-local/metadata, or CGNAT ranges unless `tools.allow_private_networks` is enabled. Tool API keys (Context7/Brave/Tavily) are masked in `GET /api/config` like all other keys.

## Limitations & Notes

- **Client tool calling requires synth mode.** With synth mode OFF, `/v1/chat/completions` stays text-only: a `tools`/`tool_choice` array is ignored and responses always close with `finish_reason: "stop"`. Single-slot agentic use has no fusion value; point the client at the model directly instead. With synth mode ON, client tool calling is fully supported; see [Agentic tool calling on /v1](#agentic-tool-calling-on-v1).
- **Agentic latency multiplies.** Every step of a client's tool loop runs the full panel (N parallel drafts + 1 synth call). Best-answer-over-speed by design: budget client timeouts for `steps × (draft + synth)` on local models.
- **Reasoning models with small `max_tokens`.** A synth model that spends heavily on reasoning tokens can exhaust a small `max_tokens` budget before emitting any answer text, returning empty content. Give reasoning-heavy synth models generous token budgets.
- **Single process.** The server runs as a single process (there is no `--workers` option). Slot configuration lives in process memory, so multiple workers would serve stale config after a settings change. This is not a practical limit: requests are async and the bottleneck is model inference, not the web server.
- **Prompt-compression middleware.** If you route this app through prompt-compression or context-reduction middleware, exempt the Synthesizer stage: synthesis quality depends on the synth model seeing the other slots' full drafts, and lossy compression of those drafts degrades the merged answer silently. Compressing multi-turn *history* upstream is fine (and saves tokens × number of slots).

## Running Tests

```bash
pip install -r requirements-dev.txt
python3 -m pytest tests/ -v
```

Tests are fully offline: upstream HTTP calls are mocked with `respx`.

## Requirements

- Python 3.10+
- At least one model source:
  - [Ollama](https://ollama.com) for local models
  - an OpenAI-compatible server (`llama-server`, vLLM, ...) for self-hosted `/v1` endpoints
  - an OpenRouter API key for cloud models (or set `OPENROUTER_API_KEY`)
- `ddgs` + `trafilatura` for the web tools. Both are in `requirements.txt`; if either is missing, those tools report themselves unavailable and everything else works

## Project Structure

```
fusion-app/
├── main.py                         # Entry point (host/port/--insecure flags)
├── requirements.txt                # Python dependencies
├── requirements-dev.txt            # Test dependencies (pytest, respx)
├── docs/                           # README screenshots
├── fusion_app/
│   ├── __init__.py
│   ├── config.py                   # Config persistence (~/.fusion_app/config.json)
│   ├── panel.py                    # Panel orchestrator (5-slot manager + synthesizer)
│   ├── api.py                      # FastAPI application (all routes)
│   ├── races.py                    # Saved races (~/.fusion_app/races/)
│   ├── v1_agentic.py               # Client tool calling on /v1 (agentic synth mode)
│   ├── providers/
│   │   ├── __init__.py
│   │   ├── base.py                 # Provider interface, think stripping/splitting, metrics
│   │   ├── openrouter.py           # OpenRouter + any OpenAI-compatible /v1 server
│   │   └── ollama.py               # Ollama local API
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── base.py                 # Tool interface
│   │   ├── registry.py             # Assembles enabled tools; dispatches calls
│   │   ├── context7.py             # Library documentation lookup (Context7)
│   │   └── web.py                  # web_search + web_fetch (SSRF-guarded)
│   └── static/
│       ├── index.html              # Dashboard UI
│       ├── instructions.html       # Built-in Instructions tab content
│       ├── style.css               # "Solar Forge" theme
│       ├── app.js                  # Panel, Settings, Synth Prompt, Instructions views
│       ├── race.js                 # Race tab (live + replay)
│       └── fonts/                  # Bundled web fonts
├── tests/
│   ├── conftest.py                 # Shared fixtures (temp config, test client)
│   ├── test_api.py                 # API endpoint tests
│   ├── test_metrics.py             # TTFT / tokens-per-second capture and surfacing
│   ├── test_providers.py           # Provider parsing/contract tests (mocked HTTP)
│   ├── test_race.py                # Thinking capture, race stream, race storage
│   ├── test_streaming.py           # SSE streaming contract tests (mocked HTTP)
│   ├── test_tools.py               # Tool loop, SSRF, provider tool-call tests
│   └── test_v1_agentic.py          # Client tool calling on /v1
└── .gitignore
```

## License

MIT — see [LICENSE](LICENSE)
