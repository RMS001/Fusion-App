// ── Race view ──────────────────────────────────────────────────────────────
// One render path for live and replay: SSE events (live) or saved events on
// a scaled timer (replay) go through applyEvent(), then render() paints the
// state at most once per animation frame. Model output is rendered with
// textContent / DOM nodes only, never innerHTML.
//
// Token math: live counts are stream chunks (one thinking/token event = one
// unit), which only approximate tokens, so they carry a leading "~". When a
// slot's `done` brings exact totals they replace the chunk counts.
const Race = (() => {
  const SPEEDS = [1, 4, 16];
  const DEFAULT_SPEED = 16;
  const EST_TIP = "estimated from stream chunks";
  const SVG_NS = "http://www.w3.org/2000/svg";
  // Chart plot area inside the 520x210 viewBox
  const PLOT = { x0: 40, x1: 510, y0: 20, y1: 170 };
  const ACTIVE = new Set(["waiting", "thinking", "answering"]);

  const byId = (id) => document.getElementById(id);
  const promptEl = byId("racePrompt");
  const startBtn = byId("raceStartBtn");
  const stopBtn = byId("raceStopBtn");
  const modeLive = byId("raceModeLive");
  const modeReplay = byId("raceModeReplay");
  const recEl = byId("raceRec");
  const recText = byId("raceRecText");
  const msgEl = byId("raceMsg");
  const emptyEl = byId("raceEmpty");
  const resultsEl = byId("raceResults");
  const lanesEl = byId("raceLanes");
  const rateSvg = byId("raceRateChart");
  const cumSvg = byId("raceCumChart");
  const scoreBody = byId("raceScoreboard").querySelector("tbody");
  const runsEl = byId("raceRuns");

  let state = newState(null);
  let view = { state: null, lanes: [] };
  let frame = 0;
  let runToken = 0;      // bumps on every start/stop so stale async work bails
  let liveAbort = null;
  let liveClock = null;
  let liveStart = null;
  let replay = null;     // { events, i, speed, start, duration, timer }

  // ── State + reducer ──────────────────────────────────────────────────────
  function newState(mode) {
    return { mode, running: false, raceId: null, now: 0, saved: false, finishers: 0, lanes: [] };
  }

  function newLane(s) {
    return {
      slot: s.slot,
      model: s.model || "",
      provider: s.provider || "",
      status: "waiting",
      thinkText: "",
      answerText: "",
      error: null,
      thinkUnits: 0,
      answerUnits: 0,
      times: [],        // t_ms of every unit, non-decreasing
      buckets: [],      // units per whole second of t_ms
      firstMs: null,
      firstThinkMs: null,
      firstAnswerMs: null,
      transitionUnits: null,
      doneMs: null,
      latencyMs: null,
      metrics: null,
      place: null,
    };
  }

  // Deterministic and DOM-free: the same events always produce the same
  // state. It updates `s` in place (appending to long streams without
  // copying) and returns it.
  function applyEvent(s, ev) {
    if (ev.t_ms != null && ev.t_ms > s.now) s.now = ev.t_ms;
    switch (ev.type) {
      case "meta":
        s.raceId = ev.race_id;
        s.running = true;
        s.lanes = ev.slots.map(newLane);
        return s;
      case "tick":
        return s;
      case "race_end":
        s.running = false;
        s.saved = !!ev.saved;
        return s;
      case "stop":
        s.running = false;
        for (const l of s.lanes) if (ACTIVE.has(l.status)) l.status = "stopped";
        return s;
    }
    const lane = s.lanes.find((l) => l.slot === ev.slot);
    if (!lane) return s;
    if (ev.type === "thinking" || ev.type === "token") {
      addUnit(lane, ev);
    } else if (ev.type === "done") {
      lane.status = "done";
      lane.doneMs = ev.t_ms;
      lane.latencyMs = ev.latency_ms;
      lane.metrics = ev.metrics || {};
      lane.place = ++s.finishers;
    } else if (ev.type === "error") {
      lane.status = "error";
      lane.error = ev.error;
      lane.doneMs = ev.t_ms;
    }
    return s;
  }

  function addUnit(lane, ev) {
    const t = ev.t_ms;
    if (lane.firstMs == null) lane.firstMs = t;
    if (ev.type === "thinking") {
      if (lane.firstThinkMs == null) lane.firstThinkMs = t;
      lane.thinkText += ev.content;
      lane.thinkUnits++;
      if (lane.firstAnswerMs == null) lane.status = "thinking";
    } else {
      if (lane.firstAnswerMs == null) {
        lane.firstAnswerMs = t;
        lane.transitionUnits = lane.thinkUnits;
      }
      lane.answerText += ev.content;
      lane.answerUnits++;
      lane.status = "answering";
    }
    lane.times.push(t);
    const b = Math.floor(t / 1000);
    while (lane.buckets.length <= b) lane.buckets.push(0);
    lane.buckets[b]++;
  }

  // ── Derived numbers ──────────────────────────────────────────────────────
  const laneEnd = (s, lane) => lane.doneMs ?? s.now;
  const perSec = (n, ms) => (ms > 0 ? (n * 1000) / ms : null);

  // Units in the trailing 1-second window ending at t
  function rateAt(lane, t) {
    let n = 0;
    for (let i = lane.times.length - 1; i >= 0; i--) {
      const x = lane.times[i];
      if (x > t) continue;
      if (x <= t - 1000) break;
      n++;
    }
    return n;
  }

  function laneStats(s, lane) {
    const end = laneEnd(s, lane);
    const m = lane.status === "done" ? lane.metrics : null;
    const units = lane.thinkUnits + lane.answerUnits;
    const exact = m != null && m.tokens_out != null;
    const total = exact ? m.tokens_out : units;
    let think = lane.thinkUnits;
    let answer = lane.answerUnits;
    let splitEst = true;
    if (exact) {
      if (m.reasoning_tokens != null) {
        think = m.reasoning_tokens;
        answer = total - think;
        splitEst = false;
      } else {
        const tc = m.thinking_chunks ?? lane.thinkUnits;
        const ac = m.answer_chunks ?? lane.answerUnits;
        think = tc + ac ? Math.round((total * tc) / (tc + ac)) : 0;
        answer = total - think;
        splitEst = tc > 0 && ac > 0;
      }
    }
    const thinkRate =
      lane.firstThinkMs != null ? perSec(think, (lane.firstAnswerMs ?? end) - lane.firstThinkMs) : null;
    const answerRate =
      lane.firstAnswerMs != null ? perSec(answer, end - lane.firstAnswerMs) : null;
    const live = s.running && ACTIVE.has(lane.status);
    let speed;
    let speedEst;
    if (live) {
      speed = units ? rateAt(lane, end) : null;
      speedEst = true;
    } else if (m && m.tok_per_sec != null) {
      speed = m.tok_per_sec;
      speedEst = false;
    } else {
      speed = lane.firstMs != null ? perSec(total, end - lane.firstMs) : null;
      speedEst = !exact;
    }
    return {
      end, live, total, totalEst: !exact, think, answer, splitEst,
      thinkRate, answerRate, rateEst: splitEst, speed, speedEst,
    };
  }

  // Trailing-window tok/s sampled at each whole second, plus the lane's end
  function rateSeries(lane, end) {
    const pts = [{ t: 0, v: 0 }];
    for (let k = 1; k * 1000 <= end; k++) pts.push({ t: k * 1000, v: lane.buckets[k - 1] || 0 });
    if (end % 1000) pts.push({ t: end, v: rateAt(lane, end) });
    return pts;
  }

  function cumSeries(lane, end) {
    const pts = [{ t: 0, v: 0 }];
    let cum = 0;
    for (let k = 1; k * 1000 <= end; k++) {
      cum += lane.buckets[k - 1] || 0;
      pts.push({ t: k * 1000, v: cum });
    }
    if (end % 1000) pts.push({ t: end, v: lane.thinkUnits + lane.answerUnits });
    return pts;
  }

  // ── Formatting ───────────────────────────────────────────────────────────
  const fmtInt = (n) => Math.round(n).toLocaleString("en-US");
  const fmtRate = (n) => (n == null ? "—" : n.toFixed(1));
  function fmtSec(ms) {
    if (ms == null) return "—";
    if (ms < 60000) return (ms / 1000).toFixed(1) + "s";
    const sec = Math.round(ms / 1000);
    return `${Math.floor(sec / 60)}m ${sec % 60}s`;
  }
  function fmtClock(ms) {
    const sec = Math.floor(ms / 1000);
    return `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`;
  }
  function ordinal(n) {
    return n + (["th", "st", "nd", "rd"][n] || "th");
  }
  function shortName(model) {
    return model.split("/").pop().split(/[-:]/)[0] || model;
  }
  // Leading "~" plus tooltip on estimated numbers
  function setNum(node, text, est) {
    node.textContent = (est ? "~" : "") + text;
    node.title = est ? EST_TIP : "";
  }

  function mk(tag, className, text) {
    const n = document.createElement(tag);
    if (className) n.className = className;
    if (text != null) n.textContent = text;
    return n;
  }
  function svgEl(tag, attrs, parent) {
    const n = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  }
  const pathD = (pts, X, Y) =>
    pts.map((p, i) => `${i ? "L" : "M"}${X(p.t).toFixed(1)},${Y(p.v).toFixed(1)}`).join(" ");

  // ── Render ───────────────────────────────────────────────────────────────
  function dispatch(ev) {
    state = applyEvent(state, ev);
    scheduleRender();
  }

  function scheduleRender() {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      render(state);
    });
  }

  function render(s) {
    modeLive.classList.toggle("on", s.mode === "live");
    modeReplay.classList.toggle("on", s.mode === "replay");
    if (s.running) {
      recEl.style.display = "";
      recText.textContent =
        s.mode === "live"
          ? `Recording ${fmtClock(s.now)}`
          : `Replaying ${fmtClock(s.now)} at ${replay ? replay.speed : DEFAULT_SPEED}x`;
    } else {
      recEl.style.display = "none";
    }
    startBtn.disabled = liveAbort != null;
    stopBtn.disabled = !(liveAbort || replay);

    if (!s.lanes.length) {
      emptyEl.style.display = "";
      resultsEl.style.display = "none";
      return;
    }
    emptyEl.style.display = "none";
    resultsEl.style.display = "";
    if (view.state !== s || view.lanes.length !== s.lanes.length) buildLanes(s);

    const stats = s.lanes.map((l) => laneStats(s, l));
    const maxTotal = Math.max(1, ...stats.map((st) => st.total));
    const rates = s.lanes.map((l, i) => rateSeries(l, stats[i].end));
    const maxRate = Math.max(1, ...rates.flat().map((p) => p.v));
    s.lanes.forEach((lane, i) => updateLane(view.lanes[i], lane, stats[i], rates[i], maxRate, maxTotal));
    drawCharts(s, stats, rates);
    renderScoreboard(s, stats);
  }

  function buildLanes(s) {
    lanesEl.textContent = "";
    view = { state: s, lanes: [] };
    for (const lane of s.lanes) {
      const card = mk("article", `race-card race-lane series-${lane.slot}`);

      const head = mk("div", "race-lane-head");
      const pill = mk("span", "race-pill");
      head.append(mk("span", "race-lbl", `Slot ${lane.slot}`), pill);

      const ident = mk("div");
      ident.append(mk("div", "race-model", lane.model || "—"), mk("div", "race-provider", lane.provider));

      const speedRow = mk("div", "race-speed");
      const speedBox = mk("div");
      const big = mk("span", "race-big");
      const unit = mk("span", "race-unit");
      speedBox.append(big, unit);
      const spark = svgEl("svg", { viewBox: "0 0 120 36", class: "race-spark", "aria-hidden": "true" });
      const sparkPath = svgEl("path", {}, spark);
      speedRow.append(speedBox, spark);

      const statsRow = mk("div", "race-stats");
      const statVal = (label) => {
        const cell = mk("div");
        const val = mk("div", "race-stat-val");
        cell.append(mk("div", "race-lbl", label), val);
        statsRow.appendChild(cell);
        return val;
      };
      const ttft = statVal("TTFT");
      const elapsed = statVal("Elapsed");
      const tokens = statVal("Tokens");

      const split = mk("div");
      const bar = mk("div", "race-split-bar");
      const barThink = mk("div", "race-split-think");
      const barAnswer = mk("div", "race-split-answer");
      bar.append(barThink, barAnswer);
      const legend = mk("div", "race-split-legend");
      const legThink = mk("span");
      const legAnswer = mk("span");
      legend.append(legThink, legAnswer);
      split.append(bar, legend);

      const stream = mk("div", "race-stream");
      const thinkSpan = mk("span", "race-think");
      const answerSpan = mk("span", "race-answer");
      const cursor = mk("span", "cursor");
      cursor.setAttribute("aria-hidden", "true");
      const err = mk("div", "error");
      stream.append(thinkSpan, answerSpan, cursor, err);

      card.append(head, ident, speedRow, statsRow, split, stream);
      lanesEl.appendChild(card);
      view.lanes.push({
        pill, big, unit, sparkPath, ttft, elapsed, tokens, barThink, barAnswer,
        legThink, legAnswer, stream, thinkSpan, answerSpan, cursor, err,
        thinkLen: -1, answerLen: -1,
      });
    }
  }

  function statusText(lane) {
    if (lane.status === "done") return `${ordinal(lane.place)}, done ${fmtSec(lane.latencyMs ?? lane.doneMs)}`;
    return lane.status;
  }

  function updateLane(v, lane, st, rates, maxRate, maxTotal) {
    v.pill.textContent = statusText(lane);
    v.pill.className = `race-pill is-${lane.status}`;

    setNum(v.big, st.speed == null ? "—" : fmtRate(st.speed), st.speed != null && st.speedEst);
    v.unit.textContent = st.live ? " tok/s now" : " tok/s avg";

    const sx = (t) => 2 + (st.end > 0 ? (t / st.end) * 116 : 0);
    const sy = (val) => 34 - (val / maxRate) * 32;
    v.sparkPath.setAttribute("d", pathD(rates, sx, sy));

    v.ttft.textContent = fmtSec(lane.firstMs);
    v.elapsed.textContent = fmtSec(st.end);
    setNum(v.tokens, fmtInt(st.total), st.totalEst);

    v.barThink.style.width = `${(st.think / maxTotal) * 100}%`;
    v.barAnswer.style.width = `${(st.answer / maxTotal) * 100}%`;
    setNum(v.legThink, fmtInt(st.think), st.splitEst);
    v.legThink.textContent = "thinking " + v.legThink.textContent;
    setNum(v.legAnswer, fmtInt(st.answer), st.splitEst);
    v.legAnswer.textContent = "answer " + v.legAnswer.textContent;

    let grew = false;
    if (lane.thinkText.length !== v.thinkLen) {
      v.thinkSpan.textContent = lane.thinkText;
      v.thinkLen = lane.thinkText.length;
      grew = true;
    }
    if (lane.answerText.length !== v.answerLen) {
      v.answerSpan.textContent = lane.answerText;
      v.answerLen = lane.answerText.length;
      grew = true;
    }
    v.cursor.style.display = st.live ? "" : "none";
    v.err.textContent = lane.error ? `Error: ${lane.error}` : "";
    v.err.style.display = lane.error ? "" : "none";
    if (grew || lane.error) v.stream.scrollTop = v.stream.scrollHeight;
  }

  // ── Charts ───────────────────────────────────────────────────────────────
  function niceStep(raw) {
    if (raw <= 1) return 1;
    const p = 10 ** Math.floor(Math.log10(raw));
    for (const m of [1, 2, 5, 10]) if (m * p >= raw) return m * p;
    return 10 * p;
  }

  const fmtTick = (v) => (v >= 1000 ? (v / 1000).toFixed(1) + "k" : String(v));

  function drawCharts(s, stats, rates) {
    const nowMs = s.running ? s.now : null;
    const xMax = Math.max(1000, s.now);
    const rateLines = s.lanes.map((lane, i) => {
      const pts = rates[i];
      const last = pts[pts.length - 1];
      return {
        lane,
        pts,
        dot: lane.status === "done" ? last : null,
        label: `${shortName(lane.model)}${lane.status === "done" ? " done" : ""}`,
      };
    });
    drawChart(rateSvg, rateLines, xMax, nowMs,
      "Line chart of tokens per second over time. " +
        s.lanes.map((l, i) => `${l.model}: ${fmtRate(stats[i].speed)} tok/s`).join(", "));

    const cumLines = s.lanes.map((lane, i) => {
      const pts = cumSeries(lane, stats[i].end);
      const last = pts[pts.length - 1];
      const tail = lane.status === "done" && nowMs != null && nowMs > last.t
        ? [last, { t: nowMs, v: last.v }]
        : null;
      const marker = lane.firstAnswerMs != null && lane.transitionUnits > 0
        ? { t: lane.firstAnswerMs, v: lane.transitionUnits }
        : null;
      return { lane, pts, tail, marker, label: `${shortName(lane.model)} ~${fmtInt(last.v)}` };
    });
    drawChart(cumSvg, cumLines, xMax, nowMs,
      "Line chart of cumulative stream chunks over time. " +
        cumLines.map((c) => `${c.lane.model}: ${c.label.split(" ").pop()}`).join(", "));
  }

  function drawChart(svg, lines, xMaxMs, nowMs, aria) {
    svg.textContent = "";
    svg.setAttribute("aria-label", aria);
    const { x0, x1, y0, y1 } = PLOT;

    const xSecs = xMaxMs / 1000;
    const xStep = niceStep(xSecs / 4);
    const xMax = xStep * Math.ceil(xSecs / xStep);
    const yRaw = Math.max(1, ...lines.flatMap((l) => l.pts.map((p) => p.v)));
    const yStep = niceStep(yRaw / 4);
    const yMax = yStep * Math.ceil(yRaw / yStep);
    const X = (ms) => x0 + (ms / 1000 / xMax) * (x1 - x0);
    const Y = (v) => y1 - (v / yMax) * (y1 - y0);

    for (let v = 0; v <= yMax; v += yStep) {
      svgEl("line", { x1: x0, y1: Y(v), x2: x1, y2: Y(v), class: v ? "race-grid" : "race-axis" }, svg);
      svgEl("text", { x: x0 - 6, y: Y(v) + 3, "text-anchor": "end", class: "race-tick" }, svg).textContent = fmtTick(v);
    }
    for (let v = 0; v <= xMax; v += xStep) {
      const anchor = v === 0 ? "start" : v === xMax ? "end" : "middle";
      svgEl("text", { x: X(v * 1000), y: y1 + 18, "text-anchor": anchor, class: "race-tick" }, svg).textContent = `${v}s`;
    }
    if (nowMs != null) {
      const nx = X(nowMs);
      svgEl("line", { x1: nx, y1: y0, x2: nx, y2: y1, class: "race-now" }, svg);
      const far = nx > x1 - 70;
      svgEl("text", { x: far ? nx - 4 : nx + 4, y: y0 + 10, "text-anchor": far ? "end" : "start", class: "race-now-label" }, svg)
        .textContent = `now ${fmtClock(nowMs)}`;
    }

    const labels = [];
    for (const l of lines) {
      const g = svgEl("g", { class: `series-${l.lane.slot}` }, svg);
      svgEl("path", { d: pathD(l.pts, X, Y), class: "race-line" }, g);
      if (l.tail) svgEl("path", { d: pathD(l.tail, X, Y), class: "race-tail" }, g);
      if (l.dot) svgEl("circle", { cx: X(l.dot.t), cy: Y(l.dot.v), r: 4, class: "race-dot" }, g);
      if (l.marker) svgEl("circle", { cx: X(l.marker.t), cy: Y(l.marker.v), r: 4.5, class: "race-marker" }, g);
      const last = l.pts[l.pts.length - 1];
      labels.push({ g, text: l.label, x: X(last.t), y: Y(last.v) - 6 });
    }
    // Keep end labels from stacking on top of each other
    labels.sort((a, b) => a.y - b.y);
    for (let i = 1; i < labels.length; i++) {
      if (labels[i].y - labels[i - 1].y < 11) labels[i].y = labels[i - 1].y + 11;
    }
    for (const lb of labels) {
      const far = lb.x > x1 - 110;
      svgEl("text", {
        x: far ? lb.x - 4 : lb.x + 6,
        y: Math.max(y0 - 4, lb.y),
        "text-anchor": far ? "end" : "start",
        class: "race-end-label",
      }, lb.g).textContent = lb.text;
    }
  }

  // ── Scoreboard ───────────────────────────────────────────────────────────
  function renderScoreboard(s, stats) {
    const rows = s.lanes.map((lane, i) => {
      const st = stats[i];
      return {
        lane,
        ttft: lane.firstMs,
        thinkRate: st.thinkRate,
        answerRate: st.answerRate,
        toAnswer: lane.firstAnswerMs,
        total: lane.status === "done" ? lane.latencyMs ?? lane.doneMs : null,
        st,
      };
    });
    // Best value per timing/speed column ("min" or "max"), highlighted when 2+ lanes have one
    const best = {};
    for (const [key, dir] of [["ttft", "min"], ["thinkRate", "max"], ["answerRate", "max"], ["toAnswer", "min"], ["total", "min"]]) {
      const vals = rows.map((r) => r[key]).filter((v) => v != null);
      if (vals.length >= 2) best[key] = dir === "min" ? Math.min(...vals) : Math.max(...vals);
    }

    scoreBody.textContent = "";
    for (const r of rows) {
      const { lane, st } = r;
      const tr = document.createElement("tr");
      const cell = (text, { key, est, cls } = {}) => {
        const td = document.createElement("td");
        setNum(td, text, est);
        if (cls) td.className = cls;
        if (key && r[key] != null && r[key] === best[key]) td.classList.add("best");
        tr.appendChild(td);
      };
      const pending = s.running && ACTIVE.has(lane.status) ? "pending" : "—";
      cell(String(lane.slot));
      cell(lane.model || "—", { cls: "model-cell" });
      cell(lane.status === "done" ? ordinal(lane.place) : lane.status, { cls: `race-st is-${lane.status}` });
      cell(r.ttft == null ? pending : fmtSec(r.ttft), { key: "ttft" });
      cell(r.thinkRate == null ? pending : fmtRate(r.thinkRate), { key: "thinkRate", est: r.thinkRate != null && st.rateEst });
      cell(r.answerRate == null ? pending : fmtRate(r.answerRate), { key: "answerRate", est: r.answerRate != null && st.rateEst });
      cell(fmtInt(st.think), { est: st.splitEst });
      cell(fmtInt(st.answer), { est: st.splitEst });
      cell(r.toAnswer == null ? pending : fmtSec(r.toAnswer), { key: "toAnswer" });
      cell(r.total != null ? fmtSec(r.total) : ACTIVE.has(lane.status) && s.running ? "running" : lane.status, { key: "total" });
      scoreBody.appendChild(tr);
    }
  }

  // ── Live ─────────────────────────────────────────────────────────────────
  async function readSSE(resp, onEvent) {
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const payload = line.slice(6).trim();
        if (!payload) continue;
        let event;
        try {
          event = JSON.parse(payload);
        } catch (_) {
          continue; // skip malformed JSON
        }
        onEvent(event);
      }
    }
  }

  async function startLive() {
    const prompt = promptEl.value.trim();
    if (!prompt) return;
    stopAll();
    // Slot edits on the Panel tab live only in the browser until saved.
    if (!(await saveConfig())) {
      msgEl.className = "race-msg error";
      msgEl.textContent = saveMsg.textContent;
      return;
    }
    const token = runToken;
    liveAbort = new AbortController();
    state = newState("live");
    msgEl.className = "race-msg";
    msgEl.textContent = "Starting race…";
    scheduleRender();

    try {
      const resp = await apiFetch("/api/race/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, system_prompt: null }),
        signal: liveAbort.signal,
      });
      if (!resp.ok) throw new Error(await resp.text());
      await readSSE(resp, (ev) => {
        if (ev.type === "meta") {
          msgEl.textContent = "";
          liveStart = performance.now();
          liveClock = setInterval(() => dispatch({ type: "tick", t_ms: performance.now() - liveStart }), 200);
        }
        dispatch(ev);
        if (ev.type === "race_end") {
          msgEl.textContent = ev.saved ? "Race finished and saved." : "Race finished (not saved).";
          if (ev.saved) loadRuns();
        }
      });
    } catch (e) {
      if (token === runToken && e.name !== "AbortError") {
        msgEl.className = "race-msg error";
        msgEl.textContent = e.message;
      }
    } finally {
      if (token === runToken) {
        clearInterval(liveClock);
        liveClock = null;
        liveAbort = null;
        if (state.running) dispatch({ type: "stop" });
        scheduleRender();
      }
    }
  }

  // ── Replay ───────────────────────────────────────────────────────────────
  async function startReplay(id, speed) {
    stopAll();
    const token = runToken;
    msgEl.className = "race-msg";
    msgEl.textContent = "Loading replay…";
    try {
      const resp = await apiFetch(`/api/races/${encodeURIComponent(id)}`);
      if (!resp.ok) throw new Error(await resp.text());
      const rec = await resp.json();
      if (token !== runToken) return;
      msgEl.textContent = "";
      state = newState("replay");
      dispatch({ type: "meta", race_id: rec.id, slots: rec.slots, t_ms: 0 });
      replay = {
        events: rec.events,
        i: 0,
        speed,
        start: performance.now(),
        duration: rec.duration_ms,
        timer: setInterval(pumpReplay, 50),
      };
    } catch (e) {
      if (token !== runToken) return;
      msgEl.className = "race-msg error";
      msgEl.textContent = e.message;
    }
  }

  function pumpReplay() {
    const r = replay;
    const vt = (performance.now() - r.start) * r.speed;
    while (r.i < r.events.length && r.events[r.i].t_ms <= vt) dispatch(r.events[r.i++]);
    dispatch({ type: "tick", t_ms: Math.min(vt, r.duration) });
    if (r.i >= r.events.length && vt >= r.duration) {
      dispatch({ type: "race_end", t_ms: r.duration });
      clearInterval(r.timer);
      replay = null;
      scheduleRender();
    }
  }

  // Stops whatever is running (live fetch or replay timer)
  function stopAll() {
    runToken++;
    if (liveAbort) {
      liveAbort.abort();
      liveAbort = null;
      clearInterval(liveClock);
      liveClock = null;
    }
    if (replay) {
      clearInterval(replay.timer);
      replay = null;
    }
    if (state.running) dispatch({ type: "stop" });
    scheduleRender();
  }

  // ── Saved runs ───────────────────────────────────────────────────────────
  async function loadRuns() {
    try {
      const resp = await apiFetch("/api/races");
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const data = await resp.json();
      renderRuns(data.races);
    } catch (_) {
      runsEl.textContent = "";
      runsEl.appendChild(mk("p", "error", "Could not load saved races."));
    }
  }

  function renderRuns(races) {
    runsEl.textContent = "";
    if (!races.length) {
      runsEl.appendChild(mk("p", "placeholder", "No saved races yet."));
      return;
    }
    for (const race of races) {
      const row = mk("div", "race-run");
      const date = new Date(race.created_at).toLocaleString("en-US", {
        month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false,
      });
      const promptSpan = mk("span", "race-run-prompt", race.prompt);
      promptSpan.title = race.prompt;

      const finishers = race.results.filter((r) => !r.error && r.latency_ms != null);
      const winner = finishers.sort((a, b) => a.latency_ms - b.latency_ms)[0];
      const winSpan = winner
        ? mk("span", `race-run-winner series-${winner.slot}`, `won: ${shortName(winner.model)} ${fmtSec(winner.latency_ms)}`)
        : mk("span", "race-run-winner", "no finisher");

      let speed = DEFAULT_SPEED;
      const seg = mk("div", "race-seg");
      seg.setAttribute("role", "group");
      seg.setAttribute("aria-label", "Replay speed");
      const segBtns = SPEEDS.map((sp) => {
        const b = mk("button", null, `${sp}x`);
        b.type = "button";
        b.setAttribute("aria-pressed", String(sp === speed));
        b.addEventListener("click", () => {
          speed = sp;
          segBtns.forEach((o, j) => o.setAttribute("aria-pressed", String(SPEEDS[j] === sp)));
        });
        seg.appendChild(b);
        return b;
      });

      const replayBtn = mk("button", "btn btn-quiet", "Replay");
      replayBtn.addEventListener("click", () => startReplay(race.id, speed));
      const delBtn = mk("button", "btn btn-quiet race-del", "Delete");
      delBtn.addEventListener("click", async () => {
        if (!confirm("Delete this saved race?")) return;
        const resp = await apiFetch(`/api/races/${encodeURIComponent(race.id)}`, { method: "DELETE" });
        if (resp.ok) loadRuns();
      });

      row.append(mk("span", "race-run-date", date), promptSpan, winSpan, seg, replayBtn, delBtn);
      runsEl.appendChild(row);
    }
  }

  // ── Wiring ───────────────────────────────────────────────────────────────
  startBtn.addEventListener("click", startLive);
  stopBtn.addEventListener("click", () => {
    const wasLive = liveAbort != null;
    stopAll();
    msgEl.className = "race-msg";
    msgEl.textContent = wasLive ? "Race stopped." : "Replay stopped.";
  });
  render(state);

  return { onShow: loadRuns };
})();
