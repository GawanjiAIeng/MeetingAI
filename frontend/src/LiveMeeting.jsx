import { useEffect, useRef, useState } from "react";
import { formatBytes, formatClock } from "./lib/format";
import { IconMic, IconStop } from "./components/Icons";
import JobProgress from "./components/JobProgress";
import { runAnalysisJob } from "./lib/jobs";

// Preferred recording formats, best first. The browser picks the first it supports.
const MIME_CANDIDATES = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"];

const STATUS_LABELS = {
  ready: "Ready to record",
  requesting: "Waiting for microphone…",
  recording: "Recording",
  ended: "Meeting ended",
  error: "Microphone unavailable",
};

const extensionFor = (mimeType) => (mimeType.includes("mp4") ? "mp4" : "webm");

const IDLE_UPLOAD = { state: "idle", result: null, error: "" };
const IDLE_ANALYSIS = { state: "idle", error: "", noSpeech: false };
const BAR_COUNT = 28;

// True when the pipeline heard nothing (e.g. wrong or muted microphone).
const hasNoSpeech = (result) =>
  !result?.diarization?.segments?.length && !result?.diarization?.full_text?.trim();

// Live input level bars driven by the real microphone signal.
function LevelMeter({ stream }) {
  const barsRef = useRef([]);

  useEffect(() => {
    const bars = barsRef.current;
    if (!stream) {
      bars.forEach((bar) => bar && (bar.style.transform = "scaleY(0.08)"));
      return undefined;
    }
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return undefined;
    const context = new AudioCtx();
    const analyser = context.createAnalyser();
    analyser.fftSize = 128;
    context.createMediaStreamSource(stream).connect(analyser);
    const data = new Uint8Array(analyser.frequencyBinCount);
    let frame;
    const draw = () => {
      analyser.getByteFrequencyData(data);
      bars.forEach((bar, i) => {
        if (!bar) return;
        const value = data[Math.min(data.length - 1, i + 2)] / 255;
        bar.style.transform = `scaleY(${Math.max(0.08, value).toFixed(3)})`;
      });
      frame = requestAnimationFrame(draw);
    };
    draw();
    return () => {
      cancelAnimationFrame(frame);
      context.close();
    };
  }, [stream]);

  return (
    <div className="levelMeter" aria-hidden="true">
      {Array.from({ length: BAR_COUNT }, (_, i) => (
        <span key={i} ref={(el) => (barsRef.current[i] = el)} />
      ))}
    </div>
  );
}

function LiveMeeting({ onBusyChange, onAnalysisStart, onAnalysisComplete, onAnalysisFailed }) {
  const [status, setStatus] = useState("ready");
  const [elapsed, setElapsed] = useState(0);
  const [recording, setRecording] = useState(null);
  const [liveStream, setLiveStream] = useState(null);
  const [error, setError] = useState("");
  const [upload, setUpload] = useState(IDLE_UPLOAD);
  const [analysis, setAnalysis] = useState(IDLE_ANALYSIS);
  const [job, setJob] = useState(null);

  const recorderRef = useRef(null);
  const streamRef = useRef(null);
  const chunksRef = useRef([]);
  const timerRef = useRef(null);

  const stopTimer = () => {
    clearInterval(timerRef.current);
    timerRef.current = null;
  };

  const stopTracks = () => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    setLiveStream(null);
  };

  useEffect(() => {
    onBusyChange?.(
      status === "recording" ||
        status === "requesting" ||
        upload.state === "uploading" ||
        analysis.state === "analyzing"
    );
  }, [status, upload.state, analysis.state, onBusyChange]);

  // Release the microphone and timer if the component goes away mid-meeting.
  useEffect(() => {
    return () => {
      const recorder = recorderRef.current;
      if (recorder && recorder.state !== "inactive") {
        recorder.onstop = null;
        recorder.stop();
      }
      clearInterval(timerRef.current);
      streamRef.current?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  const startMeeting = async () => {
    setError("");
    setRecording(null);
    setUpload(IDLE_UPLOAD);
    setAnalysis(IDLE_ANALYSIS);
    setElapsed(0);

    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setStatus("error");
      setError("This browser does not support microphone recording.");
      return;
    }

    setStatus("requesting");
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      setStatus("error");
      setError(
        err.name === "NotAllowedError"
          ? "Microphone permission was denied. Allow access in your browser and try again."
          : err.name === "NotFoundError"
            ? "No microphone was found on this device."
            : err.message || "Could not access the microphone."
      );
      return;
    }

    streamRef.current = stream;
    setLiveStream(stream);
    chunksRef.current = [];

    const mimeType = MIME_CANDIDATES.find((type) => MediaRecorder.isTypeSupported(type));
    const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    recorderRef.current = recorder;

    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) chunksRef.current.push(event.data);
    };
    recorder.onstop = () => {
      const blob = new Blob(chunksRef.current, { type: recorder.mimeType || "audio/webm" });
      chunksRef.current = [];
      setRecording(blob);
      setStatus("ended");
    };

    // Emit a chunk every second so audio is kept in memory as it is recorded.
    recorder.start(1000);
    const startedAt = Date.now();
    timerRef.current = setInterval(() => {
      setElapsed(Math.floor((Date.now() - startedAt) / 1000));
    }, 250);
    setStatus("recording");
  };

  const endMeeting = () => {
    stopTimer();
    const recorder = recorderRef.current;
    if (recorder && recorder.state !== "inactive") recorder.stop();
    stopTracks();
  };

  const uploadRecording = async () => {
    if (upload.state === "uploading") return;
    if (!recording || recording.size === 0) {
      setUpload({ state: "error", result: null, error: "The recording is empty — nothing to upload." });
      return;
    }

    setUpload({ state: "uploading", result: null, error: "" });
    try {
      const formData = new FormData();
      formData.append(
        "file",
        recording,
        `live-meeting.${extensionFor(recording.type || "audio/webm")}`
      );
      // No Content-Type header: the browser sets the multipart boundary itself.
      const response = await fetch("/api/meetings/live/upload", {
        method: "POST",
        body: formData,
      });

      let data;
      try {
        data = await response.json();
      } catch {
        throw new Error(
          response.ok
            ? "The server returned an invalid response."
            : `Upload failed (HTTP ${response.status}). Is the backend running?`
        );
      }
      if (!response.ok) {
        const detail = typeof data?.detail === "string" ? data.detail : null;
        throw new Error(detail || `Upload failed (HTTP ${response.status}).`);
      }
      setUpload({ state: "done", result: data, error: "" });
    } catch (err) {
      setUpload({ state: "error", result: null, error: err.message || "Could not upload the recording." });
    }
  };

  // Analyzes the already-uploaded recording by id; the audio is not sent again.
  const analyzeRecording = async () => {
    const recordingId = upload.result?.recording_id;
    if (!recordingId || analysis.state === "analyzing") return;

    setAnalysis({ state: "analyzing", error: "", noSpeech: false });
    setJob(null);
    onAnalysisStart?.();
    try {
      const data = await runAnalysisJob(
        () =>
          fetch(`/api/meetings/live/${encodeURIComponent(recordingId)}/jobs`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: "{}",
          }),
        setJob
      );
      setAnalysis({ state: "done", error: "", noSpeech: hasNoSpeech(data) });
      onAnalysisComplete?.(data);
    } catch (err) {
      setAnalysis({ state: "error", error: err.message || "Could not reach the analysis service.", noSpeech: false });
      onAnalysisFailed?.();
    } finally {
      setJob(null);
    }
  };

  const isRecording = status === "recording";
  const isUploading = upload.state === "uploading";
  const isAnalyzing = analysis.state === "analyzing";
  const isUploaded = upload.state === "done";
  const isAnalyzed = analysis.state === "done";
  const canUpload = recording && !isUploaded;
  const canAnalyze = isUploaded && !isAnalyzed;

  // Stepper: record → upload → analyze.
  const stepState = (step) => {
    if (step === "record") {
      if (isRecording || status === "requesting") return "active";
      return recording ? "done" : "";
    }
    if (step === "upload") {
      if (isUploading) return "active";
      if (isUploaded) return "done";
      return upload.state === "error" ? "failed" : "";
    }
    if (isAnalyzing) return "active";
    if (isAnalyzed) return "done";
    return analysis.state === "error" ? "failed" : "";
  };

  const footerText = isAnalyzing
    ? ""
    : isAnalyzed
      ? "Analysis complete."
      : isUploaded
        ? "Recording saved on the server. Analyze it to generate minutes."
        : "Audio stays in your browser until you upload it.";

  return (
    <div className="live">
      <ol className="stepper">
        {[
          ["record", "Record"],
          ["upload", "Upload"],
          ["analyze", "Analyze"],
        ].map(([key, label], i) => (
          <li key={key} className={stepState(key)}>
            <span>{stepState(key) === "done" ? "✓" : i + 1}</span>
            {label}
          </li>
        ))}
      </ol>

      <div className={`recordZone ${isRecording ? "recording" : ""}`}>
        <div className="recordTop">
          <span className={`recState ${isRecording ? "on" : ""}`}>
            <i /> {STATUS_LABELS[status]}
          </span>
          <span className="timer">{formatClock(elapsed)}</span>
        </div>
        <LevelMeter stream={liveStream} />
        {recording && !isRecording && (
          <p className="recordInfo">
            {recording.type || "audio"} · {formatBytes(recording.size)}
          </p>
        )}
      </div>

      {isUploaded && !isAnalyzed && !isAnalyzing && (
        <div className="alert alertSuccess">
          Uploaded · {formatBytes(upload.result.size_bytes)}
        </div>
      )}
      {upload.state === "error" && <div className="alert alertError">{upload.error}</div>}
      {isAnalyzing && <JobProgress job={job} uploading={false} />}
      {isAnalyzed && analysis.noSpeech && (
        <div className="alert alertError" role="alert">
          <strong>No speech was detected.</strong> Check that the right microphone is
          selected and not muted, then record again.
        </div>
      )}
      {analysis.state === "error" && (
        <div className="alert alertError" role="alert">
          <strong>Analysis failed:</strong> {analysis.error}
        </div>
      )}
      {error && <div className="alert alertError">{error}</div>}

      <div className="workspaceFooter">
        <p className="muted small footNote">{footerText}</p>
        {isRecording ? (
          <button type="button" className="pill pillDanger" onClick={endMeeting}>
            <IconStop size={16} /> End meeting
          </button>
        ) : (
          <>
            <button
              type="button"
              className={`pill ${recording ? "pillOutline" : "pillGradient"}`}
              onClick={startMeeting}
              disabled={status === "requesting" || isUploading || isAnalyzing}
            >
              <IconMic size={16} /> {recording ? "Record again" : "Start meeting"}
            </button>
            {canUpload && (
              <button
                type="button"
                className="pill pillGradient"
                onClick={uploadRecording}
                disabled={isUploading || recording.size === 0}
              >
                {isUploading ? "Uploading…" : "Upload recording"}
              </button>
            )}
            {canAnalyze && (
              <button
                type="button"
                className="pill pillGradient"
                onClick={analyzeRecording}
                disabled={isAnalyzing}
              >
                {isAnalyzing ? "Analyzing…" : analysis.state === "error" ? "Retry analysis" : "Analyze meeting"}
              </button>
            )}
          </>
        )}
      </div>
    </div>
  );
}

export default LiveMeeting;
