import { useEffect, useRef, useState } from "react";
import "./App.css";
import demoMeeting from "./data/demoMeeting.json";
import LiveMeeting from "./LiveMeeting";
import Logo from "./components/Logo";
import {
  ActionItemsCard,
  MeetingHero,
  NotesCard,
  SummaryCard,
  TranscriptCard,
} from "./components/Dashboard";
import { useSpeakerColors } from "./lib/useSpeakerColors";
import { runAnalysisJob } from "./lib/jobs";
import JobProgress from "./components/JobProgress";
import {
  IconChat,
  IconChecklist,
  IconHome,
  IconMic,
  IconMoon,
  IconNote,
  IconPin,
  IconSun,
  IconUpload,
} from "./components/Icons";

const ACCEPTED = ".mp3,.mp4,.wav,.m4a,.webm";

// Remember when a result arrived (shown in the meeting header).
const withTimestamp = (data) => ({ ...data, savedAt: data.savedAt || Date.now() });

const readTheme = () => {
  try {
    return localStorage.getItem("meetingai:theme") === "dark" ? "dark" : "light";
  } catch {
    return "light";
  }
};

const NAV = [
  { id: "workspace", label: "Workspace", Icon: IconHome },
  { id: "summary", label: "Notes & key points", Icon: IconNote },
  { id: "actions", label: "Action items", Icon: IconChecklist },
  { id: "transcript", label: "Transcript", Icon: IconChat },
];

function App() {
  const [mode, setMode] = useState("upload");
  const [liveBusy, setLiveBusy] = useState(false);
  const [liveAnalyzing, setLiveAnalyzing] = useState(false);
  const [file, setFile] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [job, setJob] = useState(null);
  const [error, setError] = useState("");
  const [backendOnline, setBackendOnline] = useState(null);
  const [theme, setTheme] = useState(readTheme);
  const [activeNav, setActiveNav] = useState("workspace");
  const heroRef = useRef(null);

  const { speakers, colorFor } = useSpeakerColors(result);
  const busy = loading || liveAnalyzing;

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("meetingai:theme", theme);
    } catch {
      /* storage unavailable */
    }
  }, [theme]);

  useEffect(() => {
    const checkBackend = async () => {
      try {
        const response = await fetch("/api/health");
        if (!response.ok) throw new Error();
        const data = await response.json();
        setBackendOnline(data.status === "ok");
      } catch {
        setBackendOnline(false);
      }
    };
    checkBackend();
    const timer = setInterval(checkBackend, 15000);
    return () => clearInterval(timer);
  }, []);

  const goTo = (id) => {
    setActiveNav(id);
    const target = id === "workspace" ? heroRef.current : document.getElementById(id);
    target?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const showResult = (data) => {
    setResult(withTimestamp(data));
    setLiveAnalyzing(false);
    requestAnimationFrame(() => heroRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }));
  };

  const selectFile = (selectedFile) => {
    if (!selectedFile) return;
    setFile(selectedFile);
    setError("");
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setDragging(false);
    selectFile(event.dataTransfer.files?.[0]);
  };

  const loadDemo = () => {
    setFile(null);
    setError("");
    showResult({
      ...demoMeeting,
      isDemo: true,
      // Bundled copies of this saved run's exports (frontend/public/demo).
      exports: {
        pdf: "/demo/meeting-demo-minutes.pdf",
        docx: "/demo/meeting-demo-minutes.docx",
      },
    });
  };

  const newMeeting = () => {
    setResult(null);
    setFile(null);
    setError("");
  };

  const downloadUrl = (path) => (result?.isDemo ? path : `/api${path}`);

  const analyzeMeeting = async () => {
    if (!file || loading) return;
    setLoading(true);
    setJob(null);
    setError("");
    try {
      const formData = new FormData();
      formData.append("file", file);
      const data = await runAnalysisJob(
        () => fetch("/api/meetings/jobs", { method: "POST", body: formData }),
        setJob
      );
      showResult({ ...data, filename: data.filename || file.name });
    } catch (err) {
      setError(err.message || "Could not connect to the backend.");
    } finally {
      setLoading(false);
      setJob(null);
    }
  };

  const statusLabel =
    backendOnline === null ? "Checking…" : backendOnline ? "System online" : "Backend offline";

  return (
    <div className="page">
      <div className="pageGlow" aria-hidden="true" />

      <header className="topbar">
        <div className="brand">
          <Logo size={38} />
          <div>
            <strong>MeetingAI</strong>
            <span>Automated meeting minutes</span>
          </div>
        </div>
        <span className={`statusPill ${backendOnline ? "online" : backendOnline === false ? "offline" : ""}`}>
          <span className="statusDot" />
          {statusLabel}
        </span>
      </header>

      <div className="shell">
        {/* ---------- Icon rail ---------- */}
        <nav className="rail" aria-label="Sections">
          <div className="railTop">
            {NAV.map(({ id, label, Icon }) => (
              <button
                key={id}
                type="button"
                className={`railBtn ${activeNav === id ? "active" : ""}`}
                onClick={() => goTo(id)}
                title={label}
                aria-label={label}
              >
                <Icon />
              </button>
            ))}
          </div>
          <div className="themeSwitch" role="group" aria-label="Theme">
            <button
              type="button"
              className={theme === "light" ? "active" : ""}
              onClick={() => setTheme("light")}
              aria-label="Light theme"
              title="Light theme"
            >
              <IconSun size={17} />
            </button>
            <button
              type="button"
              className={theme === "dark" ? "active" : ""}
              onClick={() => setTheme("dark")}
              aria-label="Dark theme"
              title="Dark theme"
            >
              <IconMoon size={17} />
            </button>
          </div>
        </nav>

        {/* ---------- Main column ---------- */}
        <main className="mainCol">
          <div ref={heroRef} className="heroWrap">
            {result && (
              <MeetingHero
                result={result}
                downloadUrl={downloadUrl}
                colorFor={colorFor}
                onNewMeeting={newMeeting}
              />
            )}

            {/* Kept mounted while hidden so a live recording survives. */}
            <section className="hero heroWorkspace" hidden={Boolean(result)}>
              <div className="workspaceHead">
                <div>
                  <h1 className="heroTitle dark">New meeting</h1>
                  <p className="muted">Upload a recording or capture one live.</p>
                </div>
                <div className="segmented" role="tablist">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={mode === "upload"}
                    className={mode === "upload" ? "active" : ""}
                    onClick={() => setMode("upload")}
                    disabled={liveBusy}
                  >
                    <IconUpload size={16} /> Upload
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={mode === "live"}
                    className={mode === "live" ? "active" : ""}
                    onClick={() => setMode("live")}
                  >
                    <IconMic size={16} /> Live
                  </button>
                </div>
              </div>

              <div hidden={mode !== "live"}>
                <LiveMeeting
                  onBusyChange={setLiveBusy}
                  onAnalysisStart={() => {
                    setError("");
                    setLiveAnalyzing(true);
                  }}
                  onAnalysisComplete={showResult}
                  onAnalysisFailed={() => setLiveAnalyzing(false)}
                />
              </div>

              {mode === "upload" && (
                <>
                  <label
                    className={`dropZone ${dragging ? "dragging" : ""} ${file ? "hasFile" : ""}`}
                    onDragOver={(e) => {
                      e.preventDefault();
                      setDragging(true);
                    }}
                    onDragLeave={() => setDragging(false)}
                    onDrop={handleDrop}
                  >
                    <span className="dropIcon">
                      <IconUpload size={24} />
                    </span>
                    {file ? (
                      <>
                        <strong>{file.name}</strong>
                        <span className="muted small">
                          {(file.size / (1024 * 1024)).toFixed(2)} MB · ready for analysis
                        </span>
                      </>
                    ) : (
                      <>
                        <strong>Drop your meeting recording here</strong>
                        <span className="muted small">MP3 · MP4 · WAV · M4A · WEBM — or click to browse</span>
                      </>
                    )}
                    <input type="file" accept={ACCEPTED} onChange={(e) => selectFile(e.target.files[0])} hidden />
                  </label>

                  {loading && <JobProgress job={job} uploading={!job} />}

                  <div className="workspaceFooter">
                    <button type="button" className="pill pillOutline" onClick={loadDemo} disabled={loading}>
                      Load demo
                    </button>
                    <button
                      type="button"
                      className="pill pillGradient"
                      disabled={!file || loading}
                      onClick={analyzeMeeting}
                    >
                      {loading ? "Analyzing…" : "Analyze meeting"}
                    </button>
                  </div>
                </>
              )}

              {error && (
                <div className="alert alertError" role="alert">
                  {error}
                </div>
              )}
              {backendOnline === false && (
                <p className="offlineNote">
                  Backend not reachable — start it with{" "}
                  <code>python -m uvicorn backend.main:app --port 8000</code>, or load the demo.
                </p>
              )}
            </section>
          </div>

          <h2 className="sectionLabel" id="summary">
            <IconPin size={18} /> Notes &amp; Key Points
          </h2>
          <div className="notesGrid">
            <SummaryCard result={result} loading={busy} />
            <ActionItemsCard
              key={result?.meeting_id || "none"}
              result={result}
              downloadUrl={downloadUrl}
              colorFor={colorFor}
            />
          </div>
        </main>

        {/* ---------- Side column ---------- */}
        <aside className="sideCol">
          <NotesCard result={result} speakers={speakers} />
          <TranscriptCard result={result} loading={busy} colorFor={colorFor} />
        </aside>
      </div>

      <footer className="footer">
        <span>MeetingAI · Automated Meeting Minutes</span>
        <span className="muted">Russian · Kazakh · English · mixed-language</span>
      </footer>
    </div>
  );
}

export default App;
