"""Retry wrapper for the Groq chat client.

Groq's JSON mode sometimes rejects the model's own output
(400 "json_validate_failed", e.g. failed_generation '{"}"}'), and the free
tier often answers 429 "rate limit reached". Both are transient. This wrapper
retries them instead of failing a whole pipeline stage.

Prompts, model, temperature and the JSON shape asked for are NOT changed.
As a last resort for a JSON failure, the same request is sent once without
Groq's JSON mode and the JSON object is taken from the reply text; the caller
still validates it exactly as before.
"""
import contextvars
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

JSON_RETRIES = 2
# Parallel requests on Groq's free tier (8K tokens/minute) often hit 429;
# waiting and retrying is better than failing a stage.
RATE_LIMIT_RETRIES = 6
MAX_RATE_LIMIT_WAIT = 60.0

def effective_model(requested):
    """The model actually used: MEETING_LLM_MODEL in .env overrides the code's.

    Example: MEETING_LLM_MODEL=openai/gpt-oss-20b when gpt-oss-120b's daily
    quota is used up. A different model can give different results.
    """
    override = (os.getenv("MEETING_LLM_MODEL") or "").strip()
    return override or requested


class QuotaExceeded(RuntimeError):
    """A Groq limit that a short wait cannot fix (e.g. tokens per day)."""


# How many AI requests run at the same time (1 = the old sequential behaviour).
AI_CONCURRENCY = max(1, int(os.getenv("MEETINGAI_AI_CONCURRENCY", "4") or 4))

# Reasoning effort for gpt-oss models ("low" | "medium" | "high").
# None = the model's default (medium), i.e. the original behaviour.
# Set per analysis with use_reasoning_effort(); a default can come from
# the MEETINGAI_REASONING_EFFORT environment variable.
REASONING_EFFORT = contextvars.ContextVar(
    "meetingai_reasoning_effort",
    default=(os.getenv("MEETINGAI_REASONING_EFFORT") or None),
)
REASONING_EFFORTS = ("low", "medium", "high")


def use_reasoning_effort(effort):
    """Set the effort for this analysis; returns a token for reset_reasoning_effort()."""
    if effort is not None and effort not in REASONING_EFFORTS:
        raise ValueError(f"reasoning effort must be one of {REASONING_EFFORTS}")
    return REASONING_EFFORT.set(effort)


def reset_reasoning_effort(token):
    REASONING_EFFORT.reset(token)


def run_parallel(func, items, max_workers=None):
    """Map func over items using up to AI_CONCURRENCY threads.

    Results come back in the same order as items. Each worker runs in a copy
    of the caller's context, so per-analysis settings (reasoning effort) and
    the diagnostics trace carry over. The first exception is re-raised.
    """
    items = list(items)
    workers = min(max_workers or AI_CONCURRENCY, len(items))
    if workers <= 1:
        return [func(item) for item in items]
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="meetingai-ai") as pool:
        futures = [pool.submit(contextvars.copy_context().run, func, item) for item in items]
        return [future.result() for future in futures]


def run_in_background(func, *args, **kwargs):
    """Start func in a thread (with the caller's context); returns a Future."""
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="meetingai-bg")
    future = pool.submit(contextvars.copy_context().run, func, *args, **kwargs)
    pool.shutdown(wait=False)
    return future


def _is_json_failure(error) -> bool:
    message = str(error)
    return "json_validate_failed" in message or "Failed to generate JSON" in message


def _quota_message(error, model):
    """Readable message for a limit not worth waiting for, else None.

    Daily limits (tokens or requests per day) and waits over a minute are
    reported at once instead of blocking the analysis for many minutes.
    """
    lower = str(error).lower()
    if not ("429" in lower or "rate limit" in lower or "rate_limit" in lower):
        return None
    daily = "per day" in lower or "(tpd)" in lower or "(rpd)" in lower
    wait = _rate_limit_wait(error, cap=False)
    if not daily and (wait is None or wait <= MAX_RATE_LIMIT_WAIT):
        return None
    used = re.search(r"limit (\d+), used (\d+)", lower)
    usage = f" (used {int(used.group(2)):,} of {int(used.group(1)):,} tokens)" if used else ""
    when = f"about {max(1, round(wait / 60))} min" if wait else "a while"
    return (
        f"Groq {'daily ' if daily else ''}limit reached for model {model or 'unknown'}{usage}. "
        f"Try again in {when}, set MEETING_LLM_MODEL in .env to another model, "
        "or upgrade your Groq plan at console.groq.com/settings/billing."
    )


def _rate_limit_wait(error, cap=True):
    """Seconds to wait for a 429, or None if this isn't a rate limit."""
    message = str(error).lower()
    if not ("429" in message or "rate limit" in message or "rate_limit" in message):
        return None
    # Groq says e.g. "Please try again in 7.66s" or "in 1m2.5s".
    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", message)
    if match:
        wait = int(match.group(1) or 0) * 60 + float(match.group(2)) + 1.0
    else:
        wait = 20.0
    return min(wait, MAX_RATE_LIMIT_WAIT) if cap else wait


def extract_json_object(text: str):
    """Return the first complete JSON object found in text, or None."""
    text = text or ""
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[start:])
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _as_response(content: str):
    """Minimal object shaped like a chat completion response."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class _RetryingCompletions:
    def __init__(self, completions):
        self._completions = completions

    def create(self, **kwargs):
        if "model" in kwargs:
            kwargs = {**kwargs, "model": effective_model(kwargs["model"])}
        effort = REASONING_EFFORT.get()
        if (effort and "reasoning_effort" not in kwargs
                and str(kwargs.get("model", "")).startswith("openai/gpt-oss")):
            # Sent as extra_body so it works with any groq SDK version.
            extra = dict(kwargs.get("extra_body") or {})
            extra.setdefault("reasoning_effort", effort)
            kwargs = {**kwargs, "extra_body": extra}
        json_failures = 0
        rate_limits = 0
        while True:
            try:
                return self._completions.create(**kwargs)
            except Exception as error:
                quota = _quota_message(error, kwargs.get("model"))
                if quota:
                    # Waiting minutes (or hours) inside one request helps nobody.
                    raise QuotaExceeded(quota) from error
                if _is_json_failure(error):
                    json_failures += 1
                    if json_failures <= JSON_RETRIES:
                        print(f"Groq returned invalid JSON; retrying ({json_failures}/{JSON_RETRIES})...")
                        continue
                    if kwargs.get("response_format"):
                        print("Groq JSON mode keeps failing; retrying once without it...")
                        plain = {k: v for k, v in kwargs.items() if k != "response_format"}
                        reply = self._completions.create(**plain)
                        found = extract_json_object(reply.choices[0].message.content)
                        if found is not None:
                            return _as_response(json.dumps(found, ensure_ascii=False))
                    raise
                wait = _rate_limit_wait(error)
                if wait is not None and rate_limits < RATE_LIMIT_RETRIES:
                    rate_limits += 1
                    print(f"Groq rate limit reached; waiting {wait:.0f}s ({rate_limits}/{RATE_LIMIT_RETRIES})...")
                    time.sleep(wait)
                    continue
                raise


class RetryingClient:
    """Looks like the Groq client; chat.completions.create gains retries."""

    def __init__(self, client):
        self._client = client
        self.chat = SimpleNamespace(completions=_RetryingCompletions(client.chat.completions))

    def __getattr__(self, name):
        return getattr(self._client, name)


def with_retries(client):
    # Leave anything that isn't a chat client (e.g. a test stand-in) untouched.
    if isinstance(client, RetryingClient) or not hasattr(getattr(client, "chat", None), "completions"):
        return client
    return RetryingClient(client)
