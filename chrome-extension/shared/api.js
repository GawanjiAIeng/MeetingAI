// Backend + storage helpers shared by every extension page.

export const DEFAULT_BACKEND = "http://127.0.0.1:8000";
export const HISTORY_LIMIT = 6;

export async function getSettings() {
  const { settings } = await chrome.storage.local.get("settings");
  return { backendUrl: DEFAULT_BACKEND, includeMic: true, ...(settings || {}) };
}

export async function saveSettings(patch) {
  const current = await getSettings();
  const next = { ...current, ...patch };
  await chrome.storage.local.set({ settings: next });
  return next;
}

export const normalizeBackendUrl = (value) =>
  String(value || "").trim().replace(/\/+$/, "") || DEFAULT_BACKEND;

export async function checkHealth(backendUrl) {
  try {
    const response = await fetch(`${backendUrl}/health`, { cache: "no-store" });
    if (!response.ok) return false;
    const data = await response.json();
    return data.status === "ok";
  } catch {
    return false;
  }
}

async function readJson(response, fallbackMessage) {
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error(
      response.ok
        ? "The server returned an invalid response."
        : `${fallbackMessage} (HTTP ${response.status}). Is the backend running?`
    );
  }
  if (!response.ok) {
    const detail = typeof data?.detail === "string" ? data.detail : null;
    throw new Error(detail || `${fallbackMessage} (HTTP ${response.status}).`);
  }
  return data;
}

// POST /meetings/analyze — full pipeline on an uploaded file.
export async function analyzeFile(backendUrl, file) {
  const form = new FormData();
  form.append("file", file, file.name);
  let response;
  try {
    response = await fetch(`${backendUrl}/meetings/analyze`, { method: "POST", body: form });
  } catch {
    throw new Error(`Could not reach the backend at ${backendUrl}.`);
  }
  return readJson(response, "Analysis failed");
}

// POST /meetings/live/upload — store a recording, no AI processing.
export async function uploadRecording(backendUrl, blob) {
  const form = new FormData();
  const ext = (blob.type || "").includes("mp4") ? "mp4" : "webm";
  form.append("file", blob, `meeting-recording.${ext}`);
  let response;
  try {
    response = await fetch(`${backendUrl}/meetings/live/upload`, { method: "POST", body: form });
  } catch {
    throw new Error(`Could not reach the backend at ${backendUrl}.`);
  }
  return readJson(response, "Upload failed");
}

// POST /meetings/live/{id}/analyze — analyze a stored recording.
export async function analyzeRecording(backendUrl, recordingId) {
  let response;
  try {
    response = await fetch(
      `${backendUrl}/meetings/live/${encodeURIComponent(recordingId)}/analyze`,
      { method: "POST" }
    );
  } catch {
    throw new Error(`Could not reach the backend at ${backendUrl}.`);
  }
  return readJson(response, "Analysis failed");
}

// Keep stored results small: drop fields the UI never reads.
export function compactResult(result) {
  const copy = { ...result };
  if (copy.transcription) {
    copy.transcription = { language: copy.transcription.language };
  }
  delete copy.addressee_timeline;
  return copy;
}

export async function getHistory() {
  const { history } = await chrome.storage.local.get("history");
  return Array.isArray(history) ? history : [];
}

export async function addToHistory(result, source) {
  const history = await getHistory();
  const entry = {
    id: result.meeting_id || crypto.randomUUID().replace(/-/g, ""),
    savedAt: Date.now(),
    source: source || result.filename || "Meeting",
    result: compactResult(result),
  };
  const next = [entry, ...history.filter((h) => h.id !== entry.id)].slice(0, HISTORY_LIMIT);
  await chrome.storage.local.set({ history: next });
  return entry;
}

export const exportUrl = (backendUrl, path) => (path ? `${backendUrl}${path}` : null);
