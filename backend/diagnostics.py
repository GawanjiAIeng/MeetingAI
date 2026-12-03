"""Per-meeting diagnostic trace of every LLM call in the analysis pipeline.

Wraps the existing Groq clients of the summarizer and action extractor so
each request/raw response (or error) is recorded, without touching their
prompts, models or algorithms. One JSON file is written per analysis to
data/diagnostics/. Disable with MEETING_DIAGNOSTICS=0.
"""
import contextvars
import json
import os
import sys
import time
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIAGNOSTICS_DIR = os.path.join(PROJECT_ROOT, "data", "diagnostics")
ENABLED = os.getenv("MEETING_DIAGNOSTICS", "1") != "0"

# Function name in the call stack -> readable pipeline stage.
STAGES = {
    "_generate_ai_summary": "summarization",
    "find_action_candidates": "action extraction / candidate detection",
    "_scan_candidate_window": "action extraction / candidate detection",
    "resolve_candidates_with_context": "action extraction / candidate resolution",
    "detect_addressee_context": "action extraction / addressee detection",
    "normalize_task_language": "action extraction / task language normalization",
    "refine_merged_action": "action extraction / merged task refinement",
}

_trace = contextvars.ContextVar("meeting_llm_trace", default=None)


def _caller_stage() -> str:
    frame = sys._getframe(2)
    while frame:
        stage = STAGES.get(frame.f_code.co_name)
        if stage:
            return stage
        frame = frame.f_back
    return "unknown"


class _RecordingCompletions:
    def __init__(self, completions):
        self._completions = completions

    def create(self, **kwargs):
        calls = _trace.get()
        if calls is None:
            return self._completions.create(**kwargs)
        try:
            from backend.llm_client import effective_model
        except ImportError:  # loaded standalone
            def effective_model(model):
                return model
        entry = {
            "stage": _caller_stage(),
            "model": effective_model(kwargs.get("model")),
            "response_format": kwargs.get("response_format"),
            "request_messages": kwargs.get("messages"),
        }
        started = time.monotonic()
        try:
            response = self._completions.create(**kwargs)
        except Exception as error:
            entry["error"] = f"{type(error).__name__}: {error}"
            raise
        else:
            try:
                entry["raw_response"] = response.choices[0].message.content
            except Exception:
                entry["raw_response"] = repr(response)
            return response
        finally:
            entry["seconds"] = round(time.monotonic() - started, 2)
            calls.append(entry)


class _ClientProxy:
    """Looks like the Groq client; only chat.completions.create is recorded."""

    def __init__(self, client):
        self._client = client
        self.chat = type("Chat", (), {})()
        self.chat.completions = _RecordingCompletions(client.chat.completions)

    def __getattr__(self, name):
        return getattr(self._client, name)


def install(*modules):
    """Wrap each module's module-level `client` once."""
    if not ENABLED:
        return
    for module in modules:
        client = getattr(module, "client", None)
        if client is not None and not isinstance(client, _ClientProxy):
            module.client = _ClientProxy(client)


def current_calls():
    """The live list of LLM calls for the analysis running in this context."""
    return _trace.get()


def start():
    return _trace.set([]) if ENABLED else None


def finish(token, record: dict):
    """Write the trace plus pipeline data; never raises."""
    if token is None:
        return None
    calls = _trace.get() or []
    _trace.reset(token)
    try:
        os.makedirs(DIAGNOSTICS_DIR, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = record.get("meeting_id") or "failed"
        path = os.path.join(DIAGNOSTICS_DIR, f"{stamp}_{name}.json")
        record = dict(record, llm_calls=calls)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=2, default=str)
        print(f"Diagnostics written: {path}")
        return path
    except Exception as error:
        print(f"Diagnostics could not be written: {error}")
        return None
