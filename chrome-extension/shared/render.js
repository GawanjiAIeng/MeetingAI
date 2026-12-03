// Vanilla-DOM rendering of a meeting result (mirrors the web dashboard).
// Everything from the backend is inserted as text, never as HTML.

export const SPEAKER_COLORS = [
  "#7C6CF7", "#3FB8A0", "#5B8DEF", "#F28FB1",
  "#F2A94E", "#8E7CF0", "#4BA3D9", "#E07A7A",
];

export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "style" && typeof value === "object") {
      for (const [prop, v] of Object.entries(value)) {
        node.style.setProperty(prop.startsWith("--") ? prop : prop.replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`), v);
      }
    } else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
    else if (key in node && typeof value !== "string") node[key] = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

// ---------- Icons (same paths as the web app) ---------------------------

const ICONS = {
  share: ["M12 15V4.5M8 8.5l4-4 4 4", "M7 11.5H6a1.5 1.5 0 0 0-1.5 1.5v5.5A1.5 1.5 0 0 0 6 20h12a1.5 1.5 0 0 0 1.5-1.5V13a1.5 1.5 0 0 0-1.5-1.5h-1"],
  download: ["M12 4.5v11M7.5 11L12 15.5 16.5 11", "M4.5 19.5h15"],
  pin: ["M14.5 3.5l6 6-3 1-3.5 3.5.5 4-2 2-4-4-4.5 4.5M7 13L3.5 9.5l2-2 4 .5L13 4.5z"],
  sparkle: ["M12 3.5l1.8 5 5 1.8-5 1.8-1.8 5-1.8-5-5-1.8 5-1.8z", "M18.5 15.5l.7 1.8 1.8.7-1.8.7-.7 1.8-.7-1.8-1.8-.7 1.8-.7z"],
  check: ["M6.5 12.5l3.5 3.5 7.5-8"],
  bulb: ["M9 17.5h6M10 20.5h4", "M12 3.5a6 6 0 0 0-3.5 10.9c.6.5 1 1.2 1 2V17h5v-.6c0-.8.4-1.5 1-2A6 6 0 0 0 12 3.5z"],
  search: ["M20 20l-4.2-4.2", "M17.5 11a6.5 6.5 0 1 1-13 0 6.5 6.5 0 0 1 13 0z"],
  upload: ["M12 15.5V4.5M7.5 9L12 4.5 16.5 9", "M4.5 15v2.5A2 2 0 0 0 6.5 19.5h11a2 2 0 0 0 2-2V15"],
};

export function icon(name, size = 18) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  for (const [k, v] of Object.entries({
    width: size, height: size, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor",
    "stroke-width": name === "check" ? "2.4" : "1.8", "stroke-linecap": "round",
    "stroke-linejoin": "round", "aria-hidden": "true",
  })) svg.setAttribute(k, v);
  for (const d of ICONS[name] || []) {
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", d);
    svg.append(path);
  }
  return svg;
}

// ---------- Formatting ---------------------------------------------------

export const formatClock = (seconds) => {
  const total = Math.max(0, Math.floor(Number(seconds) || 0));
  const h = Math.floor(total / 3600);
  const m = String(Math.floor((total % 3600) / 60)).padStart(2, "0");
  const s = String(total % 60).padStart(2, "0");
  return h ? `${h}:${m}:${s}` : `${m}:${s}`;
};

export const formatDate = (ms) =>
  new Date(ms).toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

export const summaryText = (summary) =>
  typeof summary === "string" ? summary : summary?.summary || summary?.text || "Summary generated successfully.";

export const getSegments = (r) => r?.diarization?.segments || r?.transcript?.segments || [];

const splitSentences = (text) =>
  String(text || "").replace(/\s+/g, " ").split(/(?<=[.!?…])\s+(?=\S)/u).map((s) => s.trim()).filter(Boolean);

const LANG_CODES = { kazakh: "KAZ", russian: "RUS", english: "ENG" };
const languageCode = (lang) => {
  const key = String(lang || "").trim().toLowerCase();
  return key ? LANG_CODES[key] || key.slice(0, 3).toUpperCase() : "—";
};

export function speakerList(result) {
  const seen = [];
  for (const s of getSegments(result)) {
    const name = s.speaker || "Unknown";
    if (!seen.includes(name)) seen.push(name);
  }
  return seen;
}

export function initials(name) {
  const parts = String(name || "?").trim().split(/\s+/).filter(Boolean);
  if (!parts.length) return "?";
  if (/^SPEAKER_\d+$/i.test(parts[0])) return parts[0].slice(-2);
  return parts.slice(0, 2).map((p) => p[0]).join("").toUpperCase();
}

const duration = (r) => getSegments(r).reduce((m, s) => Math.max(m, Number(s.end) || 0), 0);

export function downloadButtons(result, backendUrl, { compact = false } = {}) {
  const wrap = el("div", { class: "downloadButtons" });
  const { pdf, docx } = result.exports || {};
  if (pdf) wrap.append(el("a", { class: `btn btnPrimary ${compact ? "btnSm" : ""}`, href: backendUrl + pdf, target: "_blank", rel: "noreferrer" }, icon("download", 15), "PDF"));
  if (docx) wrap.append(el("a", { class: `btn ${compact ? "btnSm" : ""}`, href: backendUrl + docx, target: "_blank", rel: "noreferrer" }, icon("download", 15), "DOCX"));
  if (!pdf && !docx && result.export_error) wrap.append(el("span", { class: "tag tagRed" }, "Export failed"));
  return wrap;
}

// ---------- Dashboard ----------------------------------------------------

function heroCard(entry, backendUrl, colorFor) {
  const result = entry.result;
  const total = Math.max(1, duration(result));
  const lanes = new Map();
  for (const s of getSegments(result)) {
    const name = s.speaker || "Unknown";
    if (!lanes.has(name)) lanes.set(name, []);
    lanes.get(name).push([Number(s.start) || 0, Number(s.end) || 0]);
  }
  const laneRows = [...lanes.entries()].slice(0, 5).map(([name, spans]) =>
    el("div", { class: "lane" },
      el("span", { class: "laneName" }, el("i", { style: { background: colorFor(name) } }), name),
      el("div", { class: "laneTrack" },
        spans.map(([a, b]) => el("span", { style: {
          left: `${(a / total) * 100}%`,
          width: `${Math.max(0.6, ((b - a) / total) * 100)}%`,
          background: colorFor(name),
        } }))),
      el("span", { class: "laneTime" }, formatClock(spans.reduce((t, [a, b]) => t + Math.max(0, b - a), 0)))));

  const { pdf, docx } = result.exports || {};
  return el("div", { class: "hero heroMeeting" },
    el("div", { class: "heroArt", "aria-hidden": "true" },
      el("span", { class: "orb orbA" }), el("span", { class: "orb orbB" }), el("span", { class: "orb orbC" })),
    el("div", { class: "heroTop" },
      el("div", {},
        el("h1", { class: "heroTitle" }, String(entry.source || result.filename || "Meeting").replace(/\.[a-z0-9]+$/i, "")),
        el("p", { class: "heroMeta" },
          `${formatDate(entry.savedAt)} • ${result.transcription?.language || "Unknown language"} • ${formatClock(duration(result))}`)),
      el("div", { class: "heroActions" },
        pdf && el("a", { class: "pill pillWhite", href: backendUrl + pdf, target: "_blank", rel: "noreferrer" }, icon("share", 16), "Share PDF"),
        docx && el("a", { class: "pill pillGlass", href: backendUrl + docx, target: "_blank", rel: "noreferrer" }, icon("download", 16), "DOCX"))),
    el("div", { class: "timeline" },
      laneRows.length ? laneRows : el("p", { class: "heroEmpty" }, "No speech segments in this recording.")));
}

function summaryCard(result) {
  const text = summaryText(result.summary);
  const sentences = splitSentences(text);
  const points = sentences.slice(2, 7);
  const bulb = el("button", { type: "button", class: "bulbBtn", title: "Copy summary", "aria-label": "Copy summary" }, icon("bulb", 20));
  bulb.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(text);
      bulb.replaceChildren(icon("check", 20));
      setTimeout(() => bulb.replaceChildren(icon("bulb", 20)), 1500);
    } catch { /* clipboard unavailable */ }
  });
  const fallback = result.summary_source === "fallback";
  return el("article", { class: "card summaryCard" },
    el("h3", { class: "cardLabel" }, "Summary"),
    el("p", { class: "summaryLead" }, sentences.slice(0, 2).join(" ") || text),
    points.length ? el("h3", { class: "cardLabel" }, "Key Points") : null,
    points.length ? el("ul", { class: "keyPoints" }, points.map((p) => el("li", {}, icon("sparkle", 14), el("span", {}, p)))) : null,
    el("div", { class: "summaryFooter" },
      el("span", { class: `aiPill ${fallback ? "fallback" : ""}` }, el("span", { class: "aiRing" }), fallback ? "Fallback summary" : "AI Summary"),
      bulb));
}

function actionsCard(entry, backendUrl, colorFor) {
  const result = entry.result;
  const actions = result.action_items || [];
  const key = `done:${entry.id}`;
  const card = el("article", { class: "card actionsCard" });

  const draw = (done) => {
    const completed = done.filter((i) => i < actions.length).length;
    const toggle = async (index) => {
      const next = done.includes(index) ? done.filter((i) => i !== index) : [...done, index];
      await chrome.storage.local.set({ [key]: next });
      draw(next);
    };
    card.replaceChildren(
      el("div", { class: "actionsHead" },
        el("h3", { class: "cardLabel" }, "Action Items"),
        el("span", { class: "muted small" }, `${completed}/${actions.length}`)),
      el("div", { class: "progress" }, el("span", { style: { width: `${actions.length ? (completed / actions.length) * 100 : 0}%` } })),
      actions.length
        ? el("ul", { class: "checklist" }, actions.map((a, i) => {
            const checked = done.includes(i);
            return el("li", { class: checked ? "checked" : "" },
              el("button", {
                type: "button", class: "checkCircle", "aria-pressed": String(checked),
                "aria-label": checked ? "Mark as not done" : "Mark as done", onclick: () => toggle(i),
              }, checked ? icon("check", 13) : null),
              el("div", { class: "checkBody" },
                el("p", { class: "checkTask" }, a.task || "Action item"),
                el("p", { class: "checkMeta" },
                  el("span", { class: "miniAvatar", style: { background: colorFor(a.owner) } }, initials(a.owner)),
                  a.owner || "No owner", el("span", { class: "dot" }, "•"), a.deadline || "No deadline",
                  a.review_required ? el("span", { class: "reviewTag", title: (a.review_reasons || []).join("\n") }, "Review") : null),
                a.evidence ? el("details", { class: "evidence" }, el("summary", {}, "Evidence"), el("pre", {}, a.evidence)) : null));
          }))
        : el("p", { class: "muted small emptyNote" }, "No action items were found in this meeting."),
      result.exports?.pdf
        ? el("a", { class: "pill pillOutline block", href: backendUrl + result.exports.pdf, target: "_blank", rel: "noreferrer" }, "Download minutes")
        : null);
  };

  chrome.storage.local.get(key).then((data) => draw(Array.isArray(data[key]) ? data[key] : []));
  return card;
}

// Validation issues come as plain strings or as small objects from the
// backend (for example {index, type: "human_review_required", reasons}).
// Turn either shape into one readable sentence.
const issueText = (issue) => {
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

function notesCard(result, speakers) {
  const validation = result.action_validation;
  let items;
  if (!validation) items = [el("li", {}, "No validation data was returned for this meeting.")];
  else if (validation.valid) items = [el("li", {}, "All checks passed. Every action item is grounded in transcript evidence.")];
  else items = (validation.issues || []).slice(0, 3).map((issue) => el("li", { class: "warn" }, issueText(issue)));
  const tasks = (result.action_items || []).length;
  return el("section", { class: "card notesCard" },
    el("h2", { class: "panelTitle" }, "Notes"),
    el("div", { class: "tagRow" },
      el("span", { class: "softTag violet" }, result.transcription?.language || "Language"),
      el("span", { class: "softTag blue" }, `${speakers.length} speaker${speakers.length === 1 ? "" : "s"}`),
      el("span", { class: "softTag mint" }, `${tasks} task${tasks === 1 ? "" : "s"}`)),
    el("div", { class: "callout" }, el("h3", {}, "Extraction check"), el("ul", {}, items)));
}

function transcriptCard(result, colorFor) {
  const segments = getSegments(result);
  const list = el("div", { class: "transcriptList" });
  const draw = (query) => {
    const rows = query ? segments.filter((s) => String(s.text || "").toLowerCase().includes(query)) : segments;
    list.replaceChildren(
      ...(rows.length ? [] : [el("p", { class: "muted small" }, "No lines match your search.")]),
      ...rows.map((s) => {
        const name = s.speaker || "Unknown";
        return el("div", { class: "utterance" },
          el("span", { class: "avatar", style: { background: colorFor(name) } }, initials(name)),
          el("div", {},
            el("p", { class: "utterHead" }, el("strong", {}, name), el("span", { class: "dot" }, "•"), el("span", { class: "timeChip" }, formatClock(s.start))),
            el("p", { class: "utterText" }, s.text)));
      }));
  };
  draw("");
  return el("section", { class: "card transcriptCard" },
    el("div", { class: "transcriptHead" },
      el("h2", { class: "panelTitle" }, "Transcript"),
      el("span", { class: "langCode" }, languageCode(result.transcription?.language))),
    el("div", { class: "toast" }, icon("sparkle", 18), "Your transcript has been successfully created!"),
    segments.length
      ? el("label", { class: "searchBox" }, icon("search", 16),
          el("input", { type: "search", placeholder: `Search ${segments.length} lines…`, oninput: (e) => draw(e.target.value.toLowerCase()) }))
      : null,
    list);
}

export function renderResult(container, entry, backendUrl) {
  const result = entry.result;
  const speakers = speakerList(result);
  const colorFor = (name) => SPEAKER_COLORS[Math.max(0, speakers.indexOf(name)) % SPEAKER_COLORS.length];

  container.replaceChildren(
    heroCard(entry, backendUrl, colorFor),
    el("h2", { class: "sectionLabel" }, icon("pin", 18), "Notes & Key Points"),
    el("div", { class: "notesGrid" }, summaryCard(result), actionsCard(entry, backendUrl, colorFor)),
    el("div", { class: "reportLower" }, notesCard(result, speakers), transcriptCard(result, colorFor)));
}
