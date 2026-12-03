import { addToHistory, analyzeFile, checkHealth, getHistory, getSettings } from "./shared/api.js";
import { el, formatDate, icon, renderResult } from "./shared/render.js";

const $ = (id) => document.getElementById(id);
const ACCEPTED = /\.(mp3|mp4|wav|m4a|webm)$/i;

let settings;
let selectedId = new URLSearchParams(location.search).get("id");
let file = null;
let busy = false;

async function refreshStatus() {
  const online = await checkHealth(settings.backendUrl);
  $("status").className = `statusPill ${online ? "online" : "offline"}`;
  $("statusText").textContent = online ? "System online" : "Backend offline";
}

async function renderHistory() {
  const history = await getHistory();
  if (!selectedId || !history.some((h) => h.id === selectedId)) selectedId = history[0]?.id || null;

  $("historyEmpty").hidden = history.length > 0;
  $("historyList").replaceChildren(
    ...history.map((entry) =>
      el("li", {},
        el("button", {
          type: "button",
          class: entry.id === selectedId ? "active" : "",
          onclick: () => {
            selectedId = entry.id;
            window.history.replaceState(null, "", `?id=${encodeURIComponent(entry.id)}`);
            renderHistory();
            window.scrollTo({ top: 0, behavior: "smooth" });
          },
        },
          el("strong", {}, entry.source),
          el("span", {}, `${formatDate(entry.savedAt)} · ${(entry.result.action_items || []).length} actions`))))
  );

  const entry = history.find((h) => h.id === selectedId);
  $("emptyReport").hidden = Boolean(entry);
  $("results").hidden = !entry;
  if (entry) renderResult($("results"), entry, settings.backendUrl);
}

// ---------- File upload --------------------------------------------------

function selectFile(candidate) {
  if (!candidate || busy) return;
  if (!ACCEPTED.test(candidate.name)) {
    showError("Unsupported file type. Use MP3, MP4, WAV, M4A or WEBM.");
    return;
  }
  file = candidate;
  showError("");
  $("dropZone").classList.add("hasFile");
  $("dropIcon").replaceChildren(icon("check", 22));
  $("dropTitle").textContent = file.name;
  $("dropSub").textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB · ready`;
  $("analyzeBtn").disabled = false;
}

function showError(message) {
  $("uploadError").textContent = message;
  $("uploadError").hidden = !message;
}

async function analyze() {
  if (!file || busy) return;
  busy = true;
  showError("");
  $("analyzeBtn").disabled = true;
  $("analyzeBtn").textContent = "Analyzing…";
  $("uploadProgress").hidden = false;
  try {
    const result = await analyzeFile(settings.backendUrl, file);
    const entry = await addToHistory(result, file.name);
    selectedId = entry.id;
    window.history.replaceState(null, "", `?id=${encodeURIComponent(entry.id)}`);
    await renderHistory();
    file = null;
    $("dropZone").classList.remove("hasFile");
    $("dropIcon").replaceChildren(icon("upload", 22));
    $("dropTitle").textContent = "Drop a recording here";
    $("dropSub").textContent = "MP3 · MP4 · WAV · M4A · WEBM";
    window.scrollTo({ top: 0, behavior: "smooth" });
  } catch (error) {
    showError(error.message || String(error));
    $("analyzeBtn").disabled = false;
  } finally {
    busy = false;
    $("uploadProgress").hidden = true;
    $("analyzeBtn").textContent = "Analyze meeting";
  }
}

function wireUpload() {
  const zone = $("dropZone");
  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("dragging");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("dragging"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("dragging");
    selectFile(e.dataTransfer.files?.[0]);
  });
  $("fileInput").addEventListener("change", (e) => selectFile(e.target.files?.[0]));
  $("analyzeBtn").addEventListener("click", analyze);
  $("clearBtn").addEventListener("click", async () => {
    if (!confirmClear()) return;
    await chrome.storage.local.set({ history: [] });
    selectedId = null;
    renderHistory();
  });
}

// Inline two-step confirm instead of a blocking dialog.
let clearArmed = false;
function confirmClear() {
  if (clearArmed) {
    clearArmed = false;
    $("clearBtn").textContent = "Clear";
    return true;
  }
  clearArmed = true;
  $("clearBtn").textContent = "Click to confirm";
  setTimeout(() => {
    clearArmed = false;
    $("clearBtn").textContent = "Clear";
  }, 3000);
  return false;
}

async function init() {
  settings = await getSettings();
  $("dropIcon").replaceChildren(icon("upload", 22));
  wireUpload();
  chrome.storage.onChanged.addListener((changes, area) => {
    if (area !== "local") return;
    if (changes.settings) settings = { ...settings, ...changes.settings.newValue };
    if (changes.history || changes.settings) renderHistory();
  });
  await renderHistory();
  refreshStatus();
  if (location.hash === "#upload") $("upload").scrollIntoView();
}

init();
