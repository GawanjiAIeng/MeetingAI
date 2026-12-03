import { useEffect, useState } from "react";
import { formatClock } from "../lib/format";
import { IconCheck } from "./Icons";

const STEPS = [
  ["speakers", "Speakers"],
  ["transcription", "Transcript"],
  ["summary", "Summary"],
  ["actions", "Actions"],
  ["exports", "Export"],
];

// Live progress of a background analysis job.
function JobProgress({ job, uploading }) {
  const [elapsed, setElapsed] = useState(0);

  // Local ticking clock so the time moves between polls.
  useEffect(() => {
    const startedAt = Date.now();
    const timer = setInterval(() => setElapsed(Math.floor((Date.now() - startedAt) / 1000)), 1000);
    return () => clearInterval(timer);
  }, []);

  const index = job?.stage_index || 0;
  const count = job?.stage_count || STEPS.length;
  const label = uploading || !job ? "Uploading recording…" : job.stage_label || "Starting…";
  const pct = uploading || !job ? 4 : Math.max(6, ((Math.max(index, 1) - 0.5) / count) * 100);

  return (
    <div className="jobProgress" role="status" aria-live="polite">
      <div className="jobTop">
        <span className="spinner" />
        <strong>{label}</strong>
        <span className="jobTime">{formatClock(elapsed)}</span>
      </div>

      <div className="jobBar">
        <span style={{ width: `${pct}%` }} />
      </div>

      <ol className="jobSteps">
        {STEPS.map(([key, name], i) => {
          const state = index > i + 1 ? "done" : index === i + 1 ? "active" : "";
          return (
            <li key={key} className={state}>
              <span>{state === "done" ? <IconCheck size={11} /> : i + 1}</span>
              {name}
            </li>
          );
        })}
      </ol>

      <p className="jobNote">
        {job?.stage === "actions" && job.ai_calls != null
          ? `${job.ai_calls} AI call${job.ai_calls === 1 ? "" : "s"} so far. Each possible task is checked separately, so this is the longest step.`
          : "Long meetings can take several minutes. Keep this tab open."}
      </p>
    </div>
  );
}

export default JobProgress;
