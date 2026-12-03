// Offscreen document: captures tab (+ optional mic) audio, records it, then
// uploads and analyzes it. Offscreen pages only get chrome.runtime, so all
// state is reported to the service worker, which persists it.

import { analyzeRecording, uploadRecording } from "./shared/api.js";

const MIME_CANDIDATES = ["audio/webm;codecs=opus", "audio/webm"];

let recorder = null;
let chunks = [];
let streams = [];
let audioContext = null;

const report = (message) =>
  chrome.runtime.sendMessage({ target: "background", ...message }).catch(() => {});

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.target !== "offscreen") return false;
  const handlers = {
    start,
    stop,
    // Reply at once; the result is reported to the service worker when ready.
    analyze: async (msg) => {
      analyze(msg);
      return { ok: true };
    },
  };
  const handler = handlers[message.type];
  if (!handler) return false;
  handler(message)
    .then((value) => sendResponse(value ?? { ok: true }))
    .catch((error) => sendResponse({ ok: false, error: error.message || String(error) }));
  return true;
});

async function start({ streamId, includeMic }) {
  if (recorder && recorder.state !== "inactive") {
    throw new Error("Already recording.");
  }

  const tabStream = await navigator.mediaDevices.getUserMedia({
    audio: { mandatory: { chromeMediaSource: "tab", chromeMediaSourceId: streamId } },
    video: false,
  });
  streams = [tabStream];

  audioContext = new AudioContext();
  const mix = audioContext.createMediaStreamDestination();
  const tabSource = audioContext.createMediaStreamSource(tabStream);
  tabSource.connect(mix);
  // Capturing a tab mutes it for the user; route it back to the speakers.
  tabSource.connect(audioContext.destination);

  let micWarning = null;
  if (includeMic) {
    try {
      const micStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true },
      });
      streams.push(micStream);
      audioContext.createMediaStreamSource(micStream).connect(mix);
    } catch {
      micWarning = "Microphone unavailable — recording tab audio only.";
    }
  }

  const mimeType = MIME_CANDIDATES.find((type) => MediaRecorder.isTypeSupported(type));
  recorder = new MediaRecorder(mix.stream, mimeType ? { mimeType } : undefined);
  chunks = [];
  recorder.ondataavailable = (event) => {
    if (event.data.size > 0) chunks.push(event.data);
  };
  recorder.start(1000);
  return { ok: true, micWarning };
}

function releaseStreams() {
  streams.forEach((stream) => stream.getTracks().forEach((track) => track.stop()));
  streams = [];
  audioContext?.close().catch(() => {});
  audioContext = null;
}

async function stop({ backendUrl, discard }) {
  if (!recorder || recorder.state === "inactive") {
    releaseStreams();
    throw new Error("Not recording.");
  }
  const active = recorder;
  const finished = new Promise((resolve) => {
    active.onstop = () => resolve(new Blob(chunks, { type: active.mimeType || "audio/webm" }));
  });
  active.stop();
  releaseStreams();

  const blob = await finished;
  recorder = null;
  chunks = [];
  if (discard) return { ok: true, discarded: true };

  // Continue in the background; the popup may already be closed.
  process(blob, backendUrl);
  return { ok: true, bytes: blob.size };
}

async function process(blob, backendUrl) {
  let recordingId = null;
  try {
    if (!blob.size) throw new Error("The recording is empty — no audio was captured.");
    await report({ type: "progress", status: "uploading" });
    const uploaded = await uploadRecording(backendUrl, blob);
    recordingId = uploaded.recording_id;
    await analyze({ backendUrl, recordingId });
  } catch (error) {
    await report({ type: "failed", error: error.message || String(error), recordingId });
  }
}

async function analyze({ backendUrl, recordingId }) {
  try {
    await report({ type: "progress", status: "analyzing", recordingId });
    const result = await analyzeRecording(backendUrl, recordingId);
    await report({ type: "finished", result });
  } catch (error) {
    await report({ type: "failed", error: error.message || String(error), recordingId });
  }
  return { ok: true };
}
