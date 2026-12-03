import os
import json
import logging

from dotenv import load_dotenv
from groq import Groq

try:
    from backend.llm_client import with_retries
except ImportError:  # module loaded standalone
    def with_retries(client):
        return client

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise RuntimeError(
        "GROQ_API_KEY was not found. Add it to the .env file."
    )

# Retries Groq's transient "json_validate_failed" and 429 rate-limit errors.
client = with_retries(Groq(api_key=api_key))
logger = logging.getLogger(__name__)

FALLBACK_NOTICE = (
    "Meeting summary could not be generated automatically. "
    "See the transcript and action items below."
)
FALLBACK_EXCERPT_CHARS = 400


def _generate_ai_summary(
    transcript: str,
    language: str = "Russian"
):
    prompt = f"""Create a concise professional executive summary of this meeting.

TRANSCRIPT:
{transcript}

Rules:
1. Use ONLY information explicitly contained in the transcript.
2. Do not invent or correct names, places, numbers, dates, or facts.
3. OUTPUT LANGUAGE: {language}
   You MUST write the entire summary in {language}.
   Do not translate the summary into another language.
4. Summarize:
   - main topics discussed
   - important problems identified
   - important decisions and conclusions
   - important risks or concerns
5. Do NOT produce an action-item list.
6. Do NOT enumerate assignments such as:
   "1) person X must do Y by date Z".
7. Do NOT repeat detailed owner/deadline information.
   A separate validated action-item system handles this.
8. You may briefly mention that a decision or follow-up was agreed,
   but focus on the meeting outcome rather than task tracking.
9. Keep the summary concise and readable.
10. Preserve technical terminology from the transcript where possible.
11. Return valid JSON only.

Return:
{{
  "summary": "professional executive summary"
}}
"""
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    result = json.loads(response.choices[0].message.content)
    return result["summary"]


def build_fallback_summary(transcript: str) -> str:
    """Deterministic summary built only from the transcript text.

    It quotes the opening of the transcript verbatim and adds nothing
    else, so no tasks, owners, deadlines or decisions can be invented.
    """
    text = " ".join((transcript or "").split())
    if not text:
        return FALLBACK_NOTICE
    if len(text) <= FALLBACK_EXCERPT_CHARS:
        excerpt = text
    else:
        cut = text[:FALLBACK_EXCERPT_CHARS]
        # Prefer ending on a sentence, then on a word boundary.
        sentence_end = max(cut.rfind(mark) for mark in (". ", "! ", "? "))
        if sentence_end >= FALLBACK_EXCERPT_CHARS // 2:
            excerpt = cut[:sentence_end + 1]
        else:
            excerpt = cut.rsplit(" ", 1)[0] + " …"
    return f'{FALLBACK_NOTICE}\n\nTranscript excerpt: "{excerpt}"'


def summarize_meeting_with_status(
    transcript: str,
    language: str = "Russian"
) -> dict:
    """Try the AI summary; on any failure fall back instead of raising.

    Returns {"summary": str, "source": "ai" | "fallback", "error": str | None}.
    """
    try:
        summary = _generate_ai_summary(transcript, language=language)
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("AI summary was empty or not text")
        return {"summary": summary, "source": "ai", "error": None}
    except Exception as e:
        logger.warning("Summarization failed, using fallback summary: %s", e)
        return {
            "summary": build_fallback_summary(transcript),
            "source": "fallback",
            "error": str(e),
        }


def summarize_meeting(
    transcript: str,
    language: str = "Russian"
) -> str:
    """Summary text only; never raises on AI/JSON failures."""
    return summarize_meeting_with_status(transcript, language)["summary"]
