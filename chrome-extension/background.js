// Service worker: owns the recording session state and the offscreen recorder.
// Session status: idle → recording → uploading → analyzing → done | error

import { addToHistory, getSettings } from "./shared/api.js";

const OFFSCREEN_PATH = "offscreen.html";
const BUSY = ["recording", "uploading", "analyzing"];

async function getSession() {
  const { session } = await chrome.storage.local.get("session");
  return session || { status: "idle" };
}

async function setSession(patch, { replace = false } = {}) {
  const next = replace ? patch : { ...(await getSession()), ...patch };
  await chrome.storage.local.set({ session: next });
  return next;
}

async function setBadge(text, color) {
  await chrome.action.setBadgeText({ text });
  if (color) await chrome.action.setBadgeBackgroundColor({ color });
}

async function hasOffscreen() {
  const contexts = await chrome.runtime.getContexts({
    contextTypes: ["OFFSCREEN_DOCUMENT"],
    documentUrls: [chrome.runtime.getURL(OFFSCREEN_PATH)],
  });
  return contexts.length > 0;
}

async function ensureOffscreen() {
  if (await hasOffscreen()) return;
  await chrome.offscreen.createDocument({
    url: OFFSCREEN_PATH,
    reasons: ["USER_MEDIA"],
    justification: "Record meeting audio from the selected tab for transcription.",
  });
}

async function closeOffscreen() {
  if (await hasOffscreen()) {
    try {
      await chrome.offscreen.closeDocument();
    } catch {
      /* already closed */
    }
  }
}

const toOffscreen = (message) =>
  chrome.runtime.sendMessage({ target: "offscreen", ...message });

// A browser restart kills the recorder; don't leave a stale "recording" state.
chrome.runtime.onStartup.addListener(async () => {
  const session = await getSession();
  if (BUSY.includes(session.status)) {
    await setSession({ status: "error", error: "The browser was closed while a meeting was being processed." });
  }
  await setBadge("");
});

chrome.runtime.onInstalled.addListener(() => setBadge(""));

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.target !== "background") return false;
  handle(message)
    .then((value) => sendResponse(value ?? { ok: true }))
    .catch((error) => sendResponse({ ok: false, error: error.message || String(error) }));
  return true; // async response
});

async function handle(message) {
  switch (message.type) {
    case "start-recording": {
      const session = await getSession();
      if (BUSY.includes(session.status) && (await hasOffscreen())) {
        throw new Error("A meeting is already being recorded or processed.");
      }
      await ensureOffscreen();
      const reply = await toOffscreen({
        type: "start",
        streamId: message.streamId,
        includeMic: message.includeMic,
      });
      if (!reply?.ok) {
        await closeOffscreen();
        throw new Error(reply?.error || "Could not start recording.");
      }
      await setSession(
        {
          status: "recording",
          startedAt: Date.now(),
          tabTitle: message.tabTitle,
          tabId: message.tabId,
          includeMic: Boolean(message.includeMic),
          micWarning: reply.micWarning || null,
        },
        { replace: true }
      );
      await setBadge("REC", "#FF3355");
      return { ok: true, micWarning: reply.micWarning || null };
    }

    case "stop-recording": {
      if (!(await hasOffscreen())) {
        await setSession({ status: "error", error: "The recorder was interrupted. Please record again." });
        await setBadge("");
        return { ok: false, error: "Recorder not running." };
      }
      const { backendUrl } = await getSettings();
      const discard = Boolean(message.discard);
      const reply = await toOffscreen({ type: "stop", backendUrl, discard });
      if (discard) {
        await closeOffscreen();
        await setSession({ status: "idle" }, { replace: true });
        await setBadge("");
      } else if ((await getSession()).status === "recording") {
        // Only advance if the offscreen document hasn't already reported progress.
        await setSession({ status: "uploading", stoppedAt: Date.now() });
        await setBadge("…", "#7B3DFF");
      }
      return reply || { ok: true };
    }

    case "retry-analysis": {
      const session = await getSession();
      if (!session.recordingId) throw new Error("No uploaded recording to analyze.");
      const { backendUrl } = await getSettings();
      await ensureOffscreen();
      await setSession({ status: "analyzing", error: null });
      await setBadge("…", "#7B3DFF");
      return toOffscreen({ type: "analyze", backendUrl, recordingId: session.recordingId });
    }

    case "reset": {
      const session = await getSession();
      if (BUSY.includes(session.status) && (await hasOffscreen())) {
        throw new Error("Stop the current meeting first.");
      }
      await closeOffscreen();
      await setSession({ status: "idle" }, { replace: true });
      await setBadge("");
      return { ok: true };
    }

    // ---- progress reports from the offscreen document ----
    case "progress":
      await setSession({ status: message.status, recordingId: message.recordingId ?? (await getSession()).recordingId });
      return { ok: true };

    case "finished": {
      const session = await getSession();
      const entry = await addToHistory(message.result, session.tabTitle || "Recorded meeting");
      await setSession({ status: "done", meetingEntryId: entry.id, finishedAt: Date.now(), error: null });
      await setBadge("✓", "#00C48C");
      await closeOffscreen();
      return { ok: true };
    }

    case "failed":
      await setSession({
        status: "error",
        error: message.error,
        recordingId: message.recordingId ?? (await getSession()).recordingId,
      });
      await setBadge("!", "#FF3355");
      await closeOffscreen();
      return { ok: true };

    default:
      throw new Error(`Unknown message: ${message.type}`);
  }
}
