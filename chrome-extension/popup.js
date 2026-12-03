import {
  DEFAULT_BACKEND,
  checkHealth,
  getHistory,
  getSettings,
  normalizeBackendUrl,
  saveSettings,
} from "./shared/api.js";
import { downloadButtons, el, formatClock, formatDate } from "./shared/render.js";

const $ = (id) => document.getElementById(id);
const VIEWS = ["idleView", "recordingView", "processingView", "errorView"];

let settings = { backendUrl: DEFAULT_BACKEND, includeMic: true };
let activeTab = null;
let timerHandle = null;

const toBackground = (message) =>
  chrome.runtime.sendMessage({ target: "background", ...message });

function showView(id) {
  for (const view of VIEWS) $(view).hidden = view !== id;
}

// ---------- Backend status -----------------------------------------------

async function refreshStatus() {
  const pill = $("status");
  pill.className = "statusPill small";
  $("statusText").textContent = "Checking";
  const online = await checkHealth(settings.backendUrl);
  pill.classList.add(online ? "online" : "offline");
  $("statusText").textContent = online ? "Online" : "Offline";
  return online;
}

// ---------- Current tab --------------------------------------------------

const UNCAPTURABLE = /^(chrome|chrome-extension|edge|about|devtools|view-source):/i;

async function loadActiveTab() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  activeTab = tab || null;
  $("tabTitle").textContent = tab?.title || "Current tab";
  let host = "";
  try {
    host = tab?.url ? new URL(tab.url).host : "";
  } catch {
    host = "";
  }
  $("tabHost").textContent = host || "This page";
  if (tab?.favIconUrl && /^https?:|^data:/.test(tab.favIconUrl)) {
    $("tabIcon").src = tab.favIconUrl;
    $("tabIcon").hidden = false;
    $("tabIconFallback").hidden = true;
  }
}

// ---------- Session rendering --------------------------------------------

function startTimer(startedAt) {
  clearInterval(timerHandle);
  const tick = () => {
    $("timer").textContent = formatClock((Date.now() - startedAt) / 1000);
  };
  tick();
  timerHandle = setInterval(tick, 500);
}

async function render() {
  const { session = { status: "idle" } } = await chrome.storage.local.get("session");
  clearInterval(timerHandle);
  $("newRecordingBtn").hidden = true;

  switch (session.status) {
    case "recording":
      showView("recordingView");
      $("recordingFor").textContent = `From: ${session.tabTitle || "current tab"}`;
      $("micWarning").hidden = !session.micWarning;
      $("micWarning").textContent = session.micWarning || "";
      startTimer(session.startedAt);
      break;

    case "uploading":
    case "analyzing": {
      showView("processingView");
      const analyzing = session.status === "analyzing";
      $("stepUpload").className = analyzing ? "done" : "active";
      $("stepUpload").firstElementChild.textContent = analyzing ? "✓" : "2";
      $("stepAnalyze").className = analyzing ? "active" : "";
      $("processingText").textContent = analyzing
        ? "Transcribing, identifying speakers and extracting actions…"
        : "Uploading recording…";
      break;
    }

    case "error":
      showView("errorView");
      $("errorText").textContent = session.error || "Unknown error.";
      $("retryBtn").hidden = !session.recordingId;
      break;

    case "done":
      // The finished meeting is shown in the "latest meeting" card.
      showView(null);
      $("newRecordingBtn").hidden = false;
      break;

    default:
      showView("idleView");
  }

  await renderLatest(session);
}

async function renderLatest(session) {
  const history = await getHistory();
  const entry = history[0];
  if (!entry) {
    $("lastView").hidden = true;
    return;
  }
  const result = entry.result;
  const actions = result.action_items || [];
  // Full preview right after an analysis; a compact card otherwise
  // (Chrome caps popup height at 600px).
  const justFinished = session.status === "done" && session.meetingEntryId === entry.id;
  const preview = justFinished ? 3 : 0;
  $("lastView").hidden = false;
  $("lastActions").hidden = !justFinished;
  $("lastEyebrow").textContent = justFinished ? "✓ Analysis complete" : "Latest meeting";
  $("lastTitle").textContent = entry.source;
  $("lastMeta").textContent =
    `${formatDate(entry.savedAt)} · ${result.transcription?.language || "—"} · ` +
    `${actions.length} action item${actions.length === 1 ? "" : "s"}`;
  $("lastCount").textContent = actions.length;

  $("lastActions").replaceChildren(
    ...actions.slice(0, preview).map((a, i) =>
      el("li", {},
        el("b", {}, String(i + 1).padStart(2, "0")),
        el("div", {},
          el("p", {}, a.task || "Action item"),
          el("span", {}, `${a.owner || "No owner"} · ${a.deadline || "No deadline"}`))))
  );
  if (actions.length > preview) {
    $("lastActions").append(el("li", {}, el("b", {}, "+"), el("span", {}, `${actions.length - preview} more in the report`)));
  }
  if (!actions.length) {
    $("lastActions").append(el("li", {}, el("b", {}, "–"), el("span", {}, "No action items found")));
  }

  const buttons = $("lastButtons");
  buttons.querySelector(".downloadButtons")?.remove();
  buttons.append(downloadButtons(result, settings.backendUrl, { compact: true }));
  $("openReportBtn").onclick = () => openReport(`?id=${encodeURIComponent(entry.id)}`);
}

function openReport(suffix = "") {
  chrome.tabs.create({ url: chrome.runtime.getURL(`report.html${suffix}`) });
  window.close();
}

// ---------- Actions ------------------------------------------------------

function showIdleError(message) {
  $("idleAlert").textContent = message;
  $("idleAlert").hidden = !message;
}

async function microphoneGranted() {
  try {
    const status = await navigator.permissions.query({ name: "microphone" });
    return status.state === "granted";
  } catch {
    return false;
  }
}

async function startRecording() {
  showIdleError("");
  if (!activeTab?.id) return showIdleError("No active tab found.");
  if (UNCAPTURABLE.test(activeTab.url || "")) {
    return showIdleError("Chrome doesn't allow recording this page. Open your meeting tab first.");
  }

  const includeMic = $("micToggle").checked;
  await saveSettings({ includeMic });

  if (includeMic && !(await microphoneGranted())) {
    // Extensions must ask for the mic from a visible page once.
    chrome.tabs.create({ url: chrome.runtime.getURL("permission.html") });
    return showIdleError("Allow the microphone in the tab that just opened, then press Start again.");
  }

  const button = $("startBtn");
  button.disabled = true;
  try {
    const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: activeTab.id });
    const reply = await toBackground({
      type: "start-recording",
      streamId,
      includeMic,
      tabId: activeTab.id,
      tabTitle: activeTab.title || "Meeting tab",
    });
    if (!reply?.ok) throw new Error(reply?.error || "Could not start recording.");
  } catch (error) {
    showIdleError(error.message || String(error));
  } finally {
    button.disabled = false;
  }
  render();
}

async function stopRecording(discard) {
  $("stopBtn").disabled = true;
  $("discardBtn").disabled = true;
  try {
    await toBackground({ type: "stop-recording", discard });
  } finally {
    $("stopBtn").disabled = false;
    $("discardBtn").disabled = false;
  }
  render();
}

// ---------- Settings -----------------------------------------------------

async function ensureHostPermission(url) {
  const origin = `${new URL(url).origin}/*`;
  if (await chrome.permissions.contains({ origins: [origin] })) return true;
  return chrome.permissions.request({ origins: [origin] });
}

function setSettingsMessage(text, ok) {
  const msg = $("settingsMsg");
  msg.textContent = text;
  msg.style.color = ok === undefined ? "" : ok ? "#008a62" : "#d1002c";
}

async function testBackend(url) {
  setSettingsMessage("Testing…");
  const online = await checkHealth(url);
  setSettingsMessage(online ? "Connected ✓" : `No response from ${url}/health`, online);
  return online;
}

function wireSettings() {
  $("settingsBtn").onclick = () => {
    const panel = $("settingsPanel");
    panel.hidden = !panel.hidden;
    $("settingsBtn").classList.toggle("active", !panel.hidden);
    $("backendUrl").value = settings.backendUrl;
    setSettingsMessage("");
  };
  $("testBtn").onclick = async () => {
    let url;
    try {
      url = normalizeBackendUrl($("backendUrl").value);
      new URL(url);
    } catch {
      return setSettingsMessage("Enter a valid URL, e.g. http://127.0.0.1:8000", false);
    }
    if (!(await ensureHostPermission(url))) return setSettingsMessage("Permission to reach that address was denied.", false);
    testBackend(url);
  };
  $("saveBtn").onclick = async () => {
    let url;
    try {
      url = normalizeBackendUrl($("backendUrl").value);
      new URL(url);
    } catch {
      return setSettingsMessage("Enter a valid URL, e.g. http://127.0.0.1:8000", false);
    }
    if (!(await ensureHostPermission(url))) return setSettingsMessage("Permission to reach that address was denied.", false);
    settings = await saveSettings({ backendUrl: url });
    setSettingsMessage("Saved.", true);
    refreshStatus();
    render();
  };
}

// ---------- Init ---------------------------------------------------------

async function init() {
  settings = await getSettings();
  $("micToggle").checked = Boolean(settings.includeMic);

  $("startBtn").onclick = startRecording;
  $("stopBtn").onclick = () => stopRecording(false);
  $("discardBtn").onclick = () => stopRecording(true);
  $("dismissBtn").onclick = async () => {
    await toBackground({ type: "reset" });
    render();
  };
  $("retryBtn").onclick = async () => {
    await toBackground({ type: "retry-analysis" });
    render();
  };
  $("newRecordingBtn").onclick = async () => {
    await toBackground({ type: "reset" });
    render();
  };
  $("uploadFileBtn").onclick = () => openReport("#upload");
  $("allMeetingsBtn").onclick = () => openReport();
  wireSettings();

  chrome.storage.onChanged.addListener((changes, area) => {
    if (area === "local" && (changes.session || changes.history)) render();
  });

  await loadActiveTab();
  await render();
  refreshStatus();
}

init();
