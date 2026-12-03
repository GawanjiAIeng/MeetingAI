import { useState } from "react";
import {
  formatClock,
  getSegments,
  initials,
  languageCode,
  meetingDuration,
  speakerLanes,
  splitSentences,
  summaryText,
  issueText,
} from "../lib/format";
import {
  IconBulb,
  IconCheck,
  IconDownload,
  IconPlus,
  IconSearch,
  IconShare,
  IconSparkle,
} from "./Icons";

const savedDate = (result) =>
  new Date(result.savedAt || Date.now()).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });

/* ---------- Hero: the analysed meeting ---------------------------------- */

export function MeetingHero({ result, downloadUrl, colorFor, onNewMeeting }) {
  const lanes = speakerLanes(result).slice(0, 5);
  const total = Math.max(1, meetingDuration(result));
  const title = (result.filename || "Meeting recording").replace(/\.[a-z0-9]+$/i, "");

  return (
    <div className="hero heroMeeting">
      <div className="heroArt" aria-hidden="true">
        <span className="orb orbA" />
        <span className="orb orbB" />
        <span className="orb orbC" />
      </div>

      <div className="heroTop">
        <div>
          <h1 className="heroTitle">{title}</h1>
          <p className="heroMeta">
            {savedDate(result)} • {result.transcription?.language || "Unknown language"} •{" "}
            {formatClock(meetingDuration(result))}
            {result.isDemo && " • Demo"}
          </p>
        </div>
        <div className="heroActions">
          {result.exports?.pdf && (
            <a className="pill pillWhite" href={downloadUrl(result.exports.pdf)} target="_blank" rel="noreferrer">
              <IconShare size={16} /> Share PDF
            </a>
          )}
          {result.exports?.docx && (
            <a className="pill pillGlass" href={downloadUrl(result.exports.docx)} download>
              <IconDownload size={16} /> DOCX
            </a>
          )}
        </div>
      </div>

      <div className="timeline">
        {lanes.map((lane) => (
          <div className="lane" key={lane.name}>
            <span className="laneName">
              <i style={{ background: colorFor(lane.name) }} />
              {lane.name}
            </span>
            <div className="laneTrack">
              {lane.spans.map(([start, end], i) => (
                <span
                  key={i}
                  style={{
                    left: `${(start / total) * 100}%`,
                    width: `${Math.max(0.6, ((end - start) / total) * 100)}%`,
                    background: colorFor(lane.name),
                  }}
                />
              ))}
            </div>
            <span className="laneTime">{formatClock(lane.talkTime)}</span>
          </div>
        ))}
        {!lanes.length && <p className="heroEmpty">No speech segments in this recording.</p>}
      </div>

      <button type="button" className="pill pillGlass heroNew" onClick={onNewMeeting}>
        <IconPlus size={16} /> New meeting
      </button>
    </div>
  );
}

/* ---------- Summary + key points ---------------------------------------- */

export function SummaryCard({ result, loading }) {
  const [copied, setCopied] = useState(false);
  const text = result ? summaryText(result.summary) : "";
  const sentences = splitSentences(text);
  const lead = sentences.slice(0, 2).join(" ");
  const points = sentences.slice(2, 7);
  const isFallback = result?.summary_source === "fallback";

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard unavailable */
    }
  };

  return (
    <article className="card summaryCard">
      <h3 className="cardLabel">Summary</h3>
      {result ? (
        <>
          <p className="summaryLead">{lead || text}</p>
          {points.length > 0 && (
            <>
              <h3 className="cardLabel">Key Points</h3>
              <ul className="keyPoints">
                {points.map((point, i) => (
                  <li key={i}>
                    <IconSparkle size={14} />
                    <span>{point}</span>
                  </li>
                ))}
              </ul>
            </>
          )}
        </>
      ) : (
        <div className="skeleton">
          <span />
          <span />
          <span className="short" />
          <p className="muted small">
            {loading ? "Writing the summary…" : "The meeting summary will appear here."}
          </p>
        </div>
      )}

      <div className="summaryFooter">
        <span className={`aiPill ${loading ? "busy" : ""} ${isFallback ? "fallback" : ""}`}>
          <span className="aiRing" />
          {loading ? "AI Summarizing" : isFallback ? "Fallback summary" : result ? "AI Summary" : "AI Summarizing"}
        </span>
        <button
          type="button"
          className="bulbBtn"
          onClick={copy}
          disabled={!result}
          title={copied ? "Copied" : "Copy summary"}
          aria-label="Copy summary"
        >
          {copied ? <IconCheck size={20} /> : <IconBulb size={20} />}
        </button>
      </div>
    </article>
  );
}

/* ---------- Action items checklist -------------------------------------- */

const doneKey = (result) => `meetingai:done:${result?.meeting_id || "demo"}`;

const loadDone = (result) => {
  if (!result) return [];
  try {
    const saved = JSON.parse(localStorage.getItem(doneKey(result)) || "[]");
    return Array.isArray(saved) ? saved : [];
  } catch {
    return [];
  }
};

// Render with key={meeting_id} so ticks reload when the meeting changes.
export function ActionItemsCard({ result, downloadUrl, colorFor }) {
  const actions = result?.action_items || [];
  // Ticks are a personal checklist, remembered per meeting in this browser.
  const [done, setDone] = useState(() => loadDone(result));

  const toggle = (index) => {
    const next = done.includes(index) ? done.filter((i) => i !== index) : [...done, index];
    setDone(next);
    try {
      localStorage.setItem(doneKey(result), JSON.stringify(next));
    } catch {
      /* storage unavailable */
    }
  };

  const completed = done.filter((i) => i < actions.length).length;
  const pct = actions.length ? (completed / actions.length) * 100 : 0;

  return (
    <article className="card actionsCard" id="actions">
      <div className="actionsHead">
        <h3 className="cardLabel">Action Items</h3>
        <span className="muted small">
          {completed}/{actions.length}
        </span>
      </div>
      <div className="progress">
        <span style={{ width: `${pct}%` }} />
      </div>

      {actions.length === 0 ? (
        <p className="muted small emptyNote">
          {result ? "No action items were found in this meeting." : "Tasks, owners and deadlines will be listed here."}
        </p>
      ) : (
        <ul className="checklist">
          {actions.map((action, index) => {
            const checked = done.includes(index);
            return (
              <li key={index} className={checked ? "checked" : ""}>
                <button
                  type="button"
                  className="checkCircle"
                  onClick={() => toggle(index)}
                  aria-pressed={checked}
                  aria-label={checked ? "Mark as not done" : "Mark as done"}
                >
                  {checked && <IconCheck size={13} />}
                </button>
                <div className="checkBody">
                  <p className="checkTask">{action.task || "Action item"}</p>
                  <p className="checkMeta">
                    <span className="miniAvatar" style={{ background: colorFor(action.owner) }}>
                      {initials(action.owner)}
                    </span>
                    {action.owner || "No owner"}
                    <span className="dot">•</span>
                    {action.deadline || "No deadline"}
                    {action.review_required && <span className="reviewTag">Review</span>}
                  </p>
                  {action.evidence && (
                    <details className="evidence">
                      <summary>Evidence</summary>
                      <pre>{action.evidence}</pre>
                    </details>
                  )}
                </div>
              </li>
            );
          })}
        </ul>
      )}

      <a
        className={`pill pillOutline block ${result?.exports?.pdf ? "" : "disabled"}`}
        href={result?.exports?.pdf ? downloadUrl(result.exports.pdf) : undefined}
        target="_blank"
        rel="noreferrer"
        aria-disabled={!result?.exports?.pdf}
      >
        Download minutes
      </a>
    </article>
  );
}

/* ---------- Notes: tags + extraction check ------------------------------ */

export function NotesCard({ result, speakers }) {
  const validation = result?.action_validation;
  return (
    <section className="card notesCard" id="notes">
      <h2 className="panelTitle">Notes</h2>
      <div className="tagRow">
        {result ? (
          <>
            <span className="softTag violet">{result.transcription?.language || "Language"}</span>
            <span className="softTag blue">
              {speakers.length} speaker{speakers.length === 1 ? "" : "s"}
            </span>
            <span className="softTag mint">{(result.action_items || []).length} tasks</span>
          </>
        ) : (
          <>
            <span className="softTag violet">Russian</span>
            <span className="softTag blue">Kazakh</span>
            <span className="softTag mint">English</span>
          </>
        )}
      </div>

      <div className="callout">
        <h3>{result ? "Extraction check" : "Objective"}</h3>
        <ul>
          {!result && (
            <li>
              Turn a meeting recording into a speaker-separated transcript, a short summary and
              action items with owners and deadlines, ready to export as PDF or DOCX.
            </li>
          )}
          {result && !validation && <li>No validation data was returned for this meeting.</li>}
          {result && validation?.valid && (
            <li>All checks passed. Every action item is grounded in transcript evidence.</li>
          )}
          {result &&
            validation &&
            !validation.valid &&
            (validation.issues || []).slice(0, 3).map((issue, i) => (
              <li key={i} className="warn">
                {issueText(issue)}
              </li>
            ))}
        </ul>
      </div>
    </section>
  );
}

/* ---------- Transcript --------------------------------------------------- */

export function TranscriptCard({ result, loading, colorFor }) {
  const [query, setQuery] = useState("");
  const segments = result ? getSegments(result) : [];
  const visible = query
    ? segments.filter((s) => String(s.text || "").toLowerCase().includes(query.toLowerCase()))
    : segments;

  return (
    <section className="card transcriptCard" id="transcript">
      <div className="transcriptHead">
        <h2 className="panelTitle">Transcript</h2>
        <span className="langCode">{languageCode(result?.transcription?.language)}</span>
      </div>

      {loading && (
        <div className="toast busy">
          <span className="spinner light" /> Transcribing your meeting…
        </div>
      )}
      {!loading && result && (
        <div className="toast">
          <IconSparkle size={18} /> Your transcript has been successfully created!
        </div>
      )}

      {result && segments.length > 0 && (
        <label className="searchBox">
          <IconSearch size={16} />
          <input
            type="search"
            placeholder={`Search ${segments.length} lines…`}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </label>
      )}

      <div className="transcriptList">
        {!result && !loading && (
          <div className="transcriptEmpty">
            <div className="ghostLine" />
            <div className="ghostLine" />
            <div className="ghostLine" />
            <p className="muted small">Speaker-separated lines will appear here.</p>
          </div>
        )}
        {result && visible.length === 0 && <p className="muted small">No lines match your search.</p>}
        {visible.map((segment, index) => {
          const name = segment.speaker || "Unknown";
          return (
            <div className="utterance" key={index}>
              <span className="avatar" style={{ background: colorFor(name) }}>
                {initials(name)}
              </span>
              <div>
                <p className="utterHead">
                  <strong>{name}</strong>
                  <span className="dot">•</span>
                  <span className="timeChip">{formatClock(segment.start)}</span>
                </p>
                <p className="utterText">{segment.text}</p>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
