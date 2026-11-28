const params = new URLSearchParams(window.location.search);
const API_BASE = (params.get("api") || "http://localhost:8000").replace(/\/$/, "");
const ALLOW_CONTROL = params.get("control") === "1";
const POLL_MS = 300;

const els = {
  modelPill: document.getElementById("model-pill"),
  modelName: document.getElementById("model-name"),
  fpsValue: document.getElementById("fps-value"),
  connPill: document.getElementById("conn-pill"),
  connText: document.getElementById("conn-text"),
  statusBadge: document.getElementById("status-badge"),
  statusMessage: document.getElementById("status-message"),
  elapsedTime: document.getElementById("elapsed-time"),
  attemptCounter: document.getElementById("attempt-counter"),
  successRate: document.getElementById("success-rate"),
  historyBar: document.getElementById("history-bar"),
  camWrist: document.getElementById("cam-wrist"),
  camOverview: document.getElementById("cam-overview"),
  overlayWrist: document.getElementById("overlay-wrist"),
  overlayOverview: document.getElementById("overlay-overview"),
};

let isOnline = false;
let lastHistoryKey = "";

// Подключаем MJPEG-потоки и следим за их состоянием
function attachStream(imgEl, overlayEl, path) {
  let retryTimer = null;

  imgEl.onload = () => {
    if (retryTimer) {
      clearTimeout(retryTimer);
      retryTimer = null;
    }
    overlayEl.classList.add("hidden");
  };
  imgEl.onerror = () => {
    overlayEl.textContent = "Нет видеосигнала...";
    overlayEl.classList.remove("hidden");
    if (isOnline && !retryTimer) {
      retryTimer = setTimeout(() => {
        retryTimer = null;
        if (isOnline) reloadStream(imgEl, path);
      }, 2000);
    }
  };
  reloadStream(imgEl, path);
}

function reloadStream(imgEl, path) {
  imgEl.src = `${API_BASE}${path}?t=${Date.now()}`;
}

function reloadAllStreams() {
  reloadStream(els.camWrist, "/video/wrist");
  reloadStream(els.camOverview, "/video/overview");
}

function setConnectionState(online) {
  if (online === isOnline) return;
  isOnline = online;

  els.connPill.classList.toggle("online", online);
  els.connPill.classList.toggle("offline", !online);
  els.connText.textContent = online ? "ONLINE" : "OFFLINE";

  if (online) {
    // Бэкенд поднялся/перезапустился — переподключаем MJPEG
    reloadAllStreams();
  } else {
    els.statusBadge.dataset.status = "OFFLINE";
    els.statusBadge.textContent = "OFFLINE";
    els.statusMessage.textContent = `Нет связи с ${API_BASE} — переподключаюсь...`;
    els.overlayWrist.textContent = "Ожидание подключения к стенду...";
    els.overlayOverview.textContent = "Ожидание подключения к стенду...";
    els.overlayWrist.classList.remove("hidden");
    els.overlayOverview.classList.remove("hidden");
  }
}

function renderHistory(history, maxAttempts, attempt, status) {
  const safeMax = Math.max(1, Number(maxAttempts) || 10);
  const safeHistory = Array.isArray(history) ? history : [];
  const key = `${safeMax}|${attempt}|${status}|${safeHistory.join(",")}`;
  if (key === lastHistoryKey) return;
  lastHistoryKey = key;

  els.historyBar.style.gridTemplateColumns = `repeat(${safeMax}, 1fr)`;
  els.historyBar.innerHTML = "";

  for (let i = 0; i < safeMax; i++) {
    const slot = document.createElement("div");
    slot.className = "slot mono";
    const result = safeHistory[i];

    if (result === "success" || result === "ok") {
      slot.classList.add("success");
      slot.textContent = "✓";
    } else if (result === "fail") {
      slot.classList.add("fail");
      slot.textContent = "✕";
    } else if (status === "RUNNING" && i === safeHistory.length) {
      slot.classList.add("active");
      slot.textContent = String(i + 1);
    } else {
      slot.textContent = String(i + 1);
    }

    els.historyBar.appendChild(slot);
  }
}

function updateUI(data) {
  const model = data.model || "IDLE";
  const status = String(data.status || "IDLE").toUpperCase();
  const attempt = Number(data.attempt) || 0;
  const maxAttempts = Number(data.max_attempts) || 10;
  const history = Array.isArray(data.history) ? data.history : [];
  const successCount =
    typeof data.success_count === "number"
      ? data.success_count
      : history.filter((x) => x === "success" || x === "ok").length;
  const fps = Number(data.fps) || 0;
  const elapsed = Number(data.elapsed_sec) || 0;

  els.modelPill.dataset.model = model;
  els.modelName.textContent = model;
  els.fpsValue.textContent = fps.toFixed(1);

  els.statusBadge.dataset.status = status;
  els.statusBadge.textContent = status.replace(/_/g, " ");
  els.statusMessage.textContent = data.message || "—";
  els.elapsedTime.textContent = `${elapsed.toFixed(1)}s`;

  els.attemptCounter.textContent = `${attempt} / ${maxAttempts}`;
  const doneCount = history.length;
  const pct = doneCount > 0 ? Math.round((successCount / doneCount) * 100) : 0;
  els.successRate.textContent = `Успешно: ${successCount} (${pct}%)`;

  renderHistory(history, maxAttempts, attempt, status);
}

async function pollStatus() {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 1200);

  try {
    const res = await fetch(`${API_BASE}/status`, {
      cache: "no-store",
      signal: controller.signal,
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    setConnectionState(true);
    updateUI(data);
  } catch (err) {
    setConnectionState(false);
  } finally {
    clearTimeout(timeout);
    setTimeout(pollStatus, POLL_MS);
  }
}

// Скрытый операторский режим (?control=1): клик по бейджу модели переключает модель на бэкенде
if (ALLOW_CONTROL) {
  els.modelPill.style.cursor = "pointer";
  els.modelPill.title = "Нажми, чтобы переключить модель на бэкенде (POST /control/model)";
  els.modelPill.addEventListener("click", async () => {
    try {
      const res = await fetch(`${API_BASE}/control/model`, { method: "POST" });
      if (!res.ok) return;
      const payload = await res.json();
      if (payload.state) updateUI(payload.state);
    } catch (_) {
      // Игнорируем, если бэкенд временно недоступен
    }
  });
}

// Старт
renderHistory([], 10, 0, "IDLE");
attachStream(els.camWrist, els.overlayWrist, "/video/wrist");
attachStream(els.camOverview, els.overlayOverview, "/video/overview");
pollStatus();