// Small display helpers shared by the dashboard components.

export const formatClock = (seconds) => {
  const total = Math.max(0, Math.floor(Number(seconds) || 0));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const mm = String(m).padStart(2, "0");
  const ss = String(s).padStart(2, "0");
  return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
};

export const formatBytes = (bytes) => {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
};

// The summary has arrived in a few shapes over the project's history.
export const summaryText = (summary) =>
  typeof summary === "string"
    ? summary
    : summary?.summary || summary?.text || "Summary generated successfully.";

export const getSegments = (result) =>
  result?.diarization?.segments || result?.transcript?.segments || [];

export const meetingDuration = (result) => {
  const segments = getSegments(result);
  return segments.reduce((max, s) => Math.max(max, Number(s.end) || 0), 0);
};

export const speakerList = (result) => {
  const seen = [];
  for (const s of getSegments(result)) {
    const name = s.speaker || "Unknown";
    if (!seen.includes(name)) seen.push(name);
  }
  return seen;
};

// Soft, distinct speaker colours (cycled).
export const SPEAKER_COLORS = [
  "#7C6CF7",
  "#3FB8A0",
  "#5B8DEF",
  "#F28FB1",
  "#F2A94E",
  "#8E7CF0",
  "#4BA3D9",
  "#E07A7A",
];

export const initials = (name) => {
  const parts = String(name || "?").trim().split(/\s+/).filter(Boolean);
  if (!parts.length) return "?";
  if (/^SPEAKER_\d+$/i.test(parts[0])) return parts[0].slice(-2);
  return parts
    .slice(0, 2)
    .map((p) => p[0])
    .join("")
    .toUpperCase();
};

// Split a summary into sentences for the "key points" list (display only).
export const splitSentences = (text) =>
  String(text || "")
    .replace(/\s+/g, " ")
    .split(/(?<=[.!?…])\s+(?=\S)/u)
    .map((s) => s.trim())
    .filter(Boolean);

const LANGUAGE_CODES = { kazakh: "KAZ", russian: "RUS", english: "ENG", kk: "KAZ", ru: "RUS", en: "ENG" };

export const languageCode = (language) => {
  const key = String(language || "").trim().toLowerCase();
  if (!key) return "—";
  return LANGUAGE_CODES[key] || key.slice(0, 3).toUpperCase();
};

// Per-speaker speaking intervals, for the hero timeline.
export const speakerLanes = (result) => {
  const lanes = new Map();
  for (const s of getSegments(result)) {
    const name = s.speaker || "Unknown";
    if (!lanes.has(name)) lanes.set(name, []);
    lanes.get(name).push([Number(s.start) || 0, Number(s.end) || 0]);
  }
  return [...lanes.entries()].map(([name, spans]) => ({
    name,
    spans,
    talkTime: spans.reduce((t, [a, b]) => t + Math.max(0, b - a), 0),
  }));
};

// Validation issues come as plain strings or as small objects from the
// backend (for example {index, type: "human_review_required", reasons}).
// Turn either shape into one readable sentence.
export const issueText = (issue) => {
  if (issue == null) return "";
  if (typeof issue === "string") return issue;
  if (typeof issue !== "object") return String(issue);
  const task = issue.index ? `Task ${issue.index}` : "A task";
  const list = (v) => (Array.isArray(v) ? v : v ? [v] : []).map((x) => (typeof x === "string" ? x : JSON.stringify(x)));
  switch (issue.type) {
    case "human_review_required": {
      const reasons = list(issue.reasons);
      return `${task} needs a quick human check${reasons.length ? ": " + reasons.join("; ") : "."}`;
    }
    case "unresolved_speaker_label":
      return `${task}: owner "${issue.owner}" is a speaker label, not a name. Check who it is.`;
    case "real_name_not_confirmed":
      return `${task}: owner "${issue.owner}" is not confirmed as a real name.`;
    default: {
      const text = issue.message || issue.reason || issue.error || issue.type;
      if (text) return `${task}: ${String(text).replace(/_/g, " ")}`;
      return JSON.stringify(issue);
    }
  }
};
