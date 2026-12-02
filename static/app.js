const canvas = document.getElementById("view");
const ctx = canvas.getContext("2d");

const $ = (id) => document.getElementById(id);
const STATUS = $("status");
const LED = $("led");
const SOURCE = $("source");
const PAUSE_OVERLAY = $("pause");

const DEFAULTS = {
  range_min: 0.05,
  range_max: 12,
  use_median: true,
  median_window: 5,
  use_knn: true,
  knn_k: 3,
  knn_radius: 0.25,
  use_temporal: true,
  temporal_frames: 5,
  angular_bins: 360,
  mask_sectors: [],
};

const state = {
  cfg: { ...DEFAULTS },
  raw: [],
  pts: [],
  paused: false,
  showRaw: true,
  dirty: false,
  ws: null,
  reconnectMs: 500,
  frames: [],
  lastProc: 0,
  lastPayload: null,
  connected: false,
};

let viewW = 0;
let viewH = 0;

/* ------------------------------ canvas ------------------------------ */

function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  viewW = Math.max(1, Math.round(rect.width));
  viewH = Math.max(1, Math.round(rect.height));
  canvas.width = Math.round(viewW * dpr);
  canvas.height = Math.round(viewH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

new ResizeObserver(resize).observe(canvas);

function geometry() {
  const maxR = state.cfg.range_max || 12;
  const cx = viewW / 2;
  const cy = viewH / 2;
  const scale = (Math.min(viewW, viewH) / 2 - 26) / maxR;
  return { cx, cy, scale, maxR };
}

function toXY(angleDeg, dist, g) {
  const a = (angleDeg * Math.PI) / 180;
  return [g.cx + dist * g.scale * Math.cos(a), g.cy - dist * g.scale * Math.sin(a)];
}

function drawGrid(g) {
  const { cx, cy, scale, maxR } = g;
  const step = maxR > 8 ? 2 : 1;

  ctx.lineWidth = 1;
  ctx.strokeStyle = "#343434";
  ctx.fillStyle = "#8a8a8a";
  ctx.font = '10px Consolas, "Cascadia Mono", monospace';

  for (let d = step; d <= maxR + 0.001; d += step) {
    ctx.beginPath();
    ctx.arc(cx, cy, d * scale, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillText(`${d}`, cx + 5, cy - d * scale - 3);
  }

  ctx.strokeStyle = "#2e2e2e";
  for (let a = 0; a < 360; a += 30) {
    const rad = (a * Math.PI) / 180;
    const ex = cx + Math.cos(rad) * maxR * scale;
    const ey = cy - Math.sin(rad) * maxR * scale;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(ex, ey);
    ctx.stroke();
  }

  const axisLabels = { 0: "0", 90: "90", 180: "180", 270: "270" };
  ctx.fillStyle = "#7a7a7a";
  for (const [deg, label] of Object.entries(axisLabels)) {
    const rad = (Number(deg) * Math.PI) / 180;
    const x = cx + Math.cos(rad) * (maxR * scale + 14);
    const y = cy - Math.sin(rad) * (maxR * scale + 14);
    ctx.fillText(label, x - 8, y + 3);
  }

  ctx.fillStyle = "#666666";
  ctx.beginPath();
  ctx.arc(cx, cy, 1.8, 0, Math.PI * 2);
  ctx.fill();
}

function drawPoints(points, g, color, size, alpha) {
  if (!points.length) return;
  ctx.fillStyle = color;
  ctx.globalAlpha = alpha;
  ctx.beginPath();
  for (const [a, d] of points) {
    const [x, y] = toXY(a, d, g);
    ctx.moveTo(x + size, y);
    ctx.arc(x, y, size, 0, Math.PI * 2);
  }
  ctx.fill();
  ctx.globalAlpha = 1;
}

function drawFrame() {
  if (!viewW || !viewH) {
    ctx.clearRect(0, 0, viewW, viewH);
    requestAnimationFrame(drawFrame);
    return;
  }

  const g = geometry();

  ctx.clearRect(0, 0, viewW, viewH);
  drawGrid(g);

  if (state.showRaw) drawPoints(state.raw, g, "#7a7a7a", 1.0, 0.5);
  drawPoints(state.pts, g, "#4ec9b0", 1.6, 1.0);

  requestAnimationFrame(drawFrame);
}

/* ------------------------------ websocket ------------------------------ */

function setStatus(text, ok) {
  STATUS.textContent = text;
  STATUS.classList.toggle("ok", !!ok);
  STATUS.classList.toggle("bad", !ok);
  LED.classList.toggle("on", !!ok);
}

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  state.ws = ws;

  ws.onopen = () => {
    state.connected = true;
    state.reconnectMs = 500;
    setStatus("live", true);
  };

  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    if (msg.type === "hello" || msg.type === "cfg") {
      applyConfig(msg.cfg);
      if (msg.type === "hello") {
        SOURCE.textContent = msg.source === "serial" ? "serial" : "sim";
      }
    } else if (msg.type === "scan") {
      onScan(msg);
    }
  };

  ws.onclose = () => {
    state.connected = false;
    setStatus("нет связи", false);
    setTimeout(connect, state.reconnectMs);
    state.reconnectMs = Math.min(state.reconnectMs * 1.6, 8000);
  };

  ws.onerror = () => ws.close();
}

function onScan(msg) {
  if (state.paused) return;

  state.raw = msg.raw || [];
  state.pts = msg.pts || [];
  state.lastProc = msg.stats?.proc_ms ?? 0;
  state.lastPayload = msg;

  const now = performance.now();
  state.frames.push(now);
  while (state.frames.length && now - state.frames[0] > 1000) state.frames.shift();

  if (msg.error) setStatus("ошибка порта", false);

  updateStats(msg);
}

/* ------------------------------ stats ------------------------------ */

let lastStatsUpdate = 0;

function updateStats(msg) {
  const now = performance.now();
  if (now - lastStatsUpdate < 120) return;
  lastStatsUpdate = now;

  const raw = msg.stats?.raw ?? 0;
  const filtered = msg.stats?.filtered ?? 0;
  const dropped = raw > 0 ? Math.max(0, Math.round((1 - filtered / raw) * 100)) : 0;

  $("st-count").textContent = `${raw} -> ${filtered}`;
  $("st-drop").textContent = `${dropped}%`;
  $("st-fps").textContent = `${state.frames.length}/s`;
  $("st-proc").textContent = `${state.lastProc.toFixed(1)} ms`;

  if (state.pts.length) {
    let near = Infinity;
    for (const p of state.pts) near = Math.min(near, p[1]);
    $("st-near").textContent = `${near.toFixed(2)} m`;
  } else {
    $("st-near").textContent = "-";
  }
}

/* ------------------------------ config ------------------------------ */

function fmt(key, value) {
  if (key === "knn_radius") return `${Number(value).toFixed(2)} m`;
  if (key === "range_min" || key === "range_max") return `${Number(value)}`;
  return `${value}`;
}

function renderOutputs() {
  document.querySelectorAll("[data-val]").forEach((el) => {
    const key = el.dataset.val;
    const input = document.querySelector(`[data-cfg="${key}"]`);
    if (!input) return;
    const value = input.type === "checkbox" ? (input.checked ? 1 : 0) : input.value;
    el.textContent = fmt(key, value);
  });
}

function applyConfig(cfg) {
  if (!cfg) return;
  state.cfg = { ...DEFAULTS, ...cfg };
  state.dirty = true;

  document.querySelectorAll("[data-cfg]").forEach((el) => {
    const key = el.dataset.cfg;
    if (!(key in cfg)) return;
    if (el.type === "checkbox") el.checked = !!cfg[key];
    else el.value = cfg[key];
  });

  $("masks").value = (cfg.mask_sectors || [])
    .map(([a, b]) => `${+a.toFixed(1)}-${+b.toFixed(1)}`)
    .join(", ");

  renderOutputs();
}

function parseMasks(text) {
  return text
    .split(",")
    .map((part) => part.trim())
    .filter(Boolean)
    .map((part) => part.split(/[-–—]/).map((v) => parseFloat(v)))
    .filter((pair) => pair.length === 2 && pair.every((v) => Number.isFinite(v)))
    .map(([a, b]) => [((a % 360) + 360) % 360, ((b % 360) + 360) % 360]);
}

function collectConfig() {
  const cfg = {};
  document.querySelectorAll("[data-cfg]").forEach((el) => {
    cfg[el.dataset.cfg] = el.type === "checkbox" ? el.checked : Number(el.value);
  });
  cfg.mask_sectors = parseMasks($("masks").value);
  return cfg;
}

let sendTimer = null;

function sendConfig() {
  clearTimeout(sendTimer);
  sendTimer = setTimeout(() => {
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;
    state.ws.send(JSON.stringify({ type: "cfg", cfg: collectConfig() }));
  }, 60);
}

/* ------------------------------ controls ------------------------------ */

document.querySelectorAll("[data-cfg]").forEach((el) => {
  el.addEventListener("input", () => {
    renderOutputs();
    sendConfig();
  });
  el.addEventListener("change", () => {
    renderOutputs();
    sendConfig();
  });
});

$("masks").addEventListener("input", sendConfig);

$("show-raw").addEventListener("change", (e) => {
  state.showRaw = e.target.checked;
});

function togglePause() {
  state.paused = !state.paused;
  PAUSE_OVERLAY.classList.toggle("hidden", !state.paused);
  $("btn-pause").textContent = state.paused ? "resume" : "pause";
}

$("btn-pause").addEventListener("click", togglePause);

$("btn-reset").addEventListener("click", () => {
  applyConfig({ ...DEFAULTS });
  sendConfig();
});

$("btn-png").addEventListener("click", () => {
  const link = document.createElement("a");
  const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
  link.download = `lidar-${stamp}.png`;
  link.href = canvas.toDataURL("image/png");
  link.click();
});

window.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !["INPUT", "TEXTAREA"].includes(document.activeElement.tagName)) {
    e.preventDefault();
    togglePause();
  }
});

/* ------------------------------ boot ------------------------------ */

resize();
requestAnimationFrame(drawFrame);
connect();
setTimeout(() => {
  if (!state.connected) setStatus("нет связи", false);
}, 2500);
