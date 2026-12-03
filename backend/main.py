from fastapi import FastAPI, UploadFile, File, Form, Body, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from backend.transcriber import transcribe_audio
from backend.diarization import diarize_audio, preload_diarization_pipeline
from backend.summarizer import summarize_meeting_with_status
from backend.action_extractor import extract_meeting_actions
from backend.exporter import export_meeting_docx, export_meeting_pdf
from backend import action_extractor, diagnostics, summarizer
from backend.llm_client import reset_reasoning_effort, run_in_background, use_reasoning_effort

import os
import json
import re
import shutil
import tempfile
import threading
import time
import uuid


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORTS_DIR = os.path.join(PROJECT_ROOT, "exports")
MEETING_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
EXPORT_FORMATS = {
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pdf": "application/pdf",
}
LIVE_RECORDINGS_DIR = os.path.join(PROJECT_ROOT, "data", "live-recordings")
# Base MIME type (parameters such as ";codecs=opus" stripped) -> saved extension.
# Accepted upload formats; local diarization may need audio conversion for some formats.
LIVE_RECORDING_TYPES = {
    "audio/webm": ".webm",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp4": ".mp4",
}
LIVE_RECORDING_MAX_BYTES = 500 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024


def export_filename(meeting_id: str, export_format: str) -> str:
    return f"meeting_{meeting_id}_minutes.{export_format}"


def export_path(meeting_id: str, export_format: str) -> str:
    return os.path.join(EXPORTS_DIR, export_filename(meeting_id, export_format))


def generate_meeting_exports(meeting_id: str, meeting_result: dict) -> dict:
    """Write DOCX + PDF for a finished meeting; return download URLs only."""
    os.makedirs(EXPORTS_DIR, exist_ok=True)
    export_meeting_docx(meeting_result, export_path(meeting_id, "docx"))
    export_meeting_pdf(meeting_result, export_path(meeting_id, "pdf"))
    return {
        export_format: f"/meetings/{meeting_id}/download/{export_format}"
        for export_format in ("docx", "pdf")
    }


# Record every summarizer/extractor LLM call per analysis (data/diagnostics/).
diagnostics.install(summarizer, action_extractor)

app = FastAPI(
    title="Automated Meeting Minutes",
    description="Local AI system for meeting transcription and action-item tracking",
    version="0.1.0"
)

# Load the speaker model in the background right away, so the first meeting
# (for example a live demo) doesn't wait for it. Set MEETINGAI_PRELOAD=0 to turn off.
preload_diarization_pipeline()


# Let the MeetingAI Chrome extension and local dev pages call the API directly.
# (The Vite dev server already proxies /api, so the web app doesn't need this.)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^(chrome-extension://[a-p]{32}|http://(localhost|127\.0\.0\.1)(:\d+)?)$",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def build_meeting_result(
    diarization: dict,
    summary: str,
    action_items: list
):
    return {
        "status": "success",
        "transcript": {
            "full_text": diarization.get(
                "full_text",
                ""
            ),
            "segments": diarization.get(
                "segments",
                []
            ),
        },
        "summary": summary,
        "action_items": action_items,
        "statistics": {
            "speaker_labels": len(
                set(
                    segment.get("speaker")
                    for segment in diarization.get(
                        "segments",
                        []
                    )
                    if segment.get("speaker")
                )
            ),
            "action_items": len(action_items),
        },
    }


@app.get("/")
def root():
    return {
        "project": "Automated Meeting Minutes",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "ok"
    }


def run_stage(stage: str, func, *args, **kwargs):
    """Run one pipeline stage; label any failure with the stage name."""
    try:
        return func(*args, **kwargs)
    except Exception as e:
        raise RuntimeError(f"{stage} failed: {e}") from e


def parse_speaker_names(raw) -> dict:
    """Validate an optional user-confirmed mapping of pyannote labels to names."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="speaker_names must be a JSON object") from exc
    if not isinstance(raw, dict):
        raise HTTPException(status_code=400, detail="speaker_names must be an object")
    if len(raw) > 100:
        raise HTTPException(status_code=400, detail="Too many speaker names")
    result = {}
    for label, name in raw.items():
        if not isinstance(label, str) or not re.fullmatch(r"SPEAKER_\d+", label):
            raise HTTPException(status_code=400, detail=f"Invalid speaker label: {label!r}")
        if not isinstance(name, str) or not (1 <= len(name.strip()) <= 100):
            raise HTTPException(status_code=400, detail=f"Invalid name for {label}")
        result[label] = name.strip()
    return result


# Meeting languages the user can choose. "auto" lets Whisper detect it.
MEETING_LANGUAGES = {"en": "English", "ru": "Russian", "kk": "Kazakh"}
SUPPORTED_LANGUAGE_NAMES = {"english", "russian", "kazakh"}


def parse_language(raw) -> str | None:
    """Validate the optional meeting language: "auto", "en", "ru" or "kk"."""
    if raw is None or raw == "" or raw == "auto":
        return None
    if not isinstance(raw, str) or raw not in MEETING_LANGUAGES:
        raise HTTPException(status_code=400, detail="language must be auto, en, ru or kk")
    return raw


def parse_fast(raw) -> bool:
    """Fast mode: ask the AI model for low reasoning effort (quicker, fewer tokens)."""
    if isinstance(raw, bool):
        return raw
    return str(raw or "").strip().lower() in ("1", "true", "yes", "on")


def apply_speaker_names(diarization: dict, speaker_names: dict) -> dict:
    """Use only user-confirmed names; preserve original labels for auditing."""
    if not speaker_names:
        return diarization
    updated = dict(diarization)
    updated_segments = []
    for segment in diarization.get("segments", []):
        copied = dict(segment)
        label = copied.get("speaker")
        copied["speaker_label"] = label
        if label in speaker_names:
            copied["speaker"] = speaker_names[label]
        updated_segments.append(copied)
    updated["segments"] = updated_segments
    return updated


def run_meeting_analysis(audio_path: str, filename: str, speaker_names: dict = None,
                         progress=None, language: str | None = None,
                         fast: bool = False) -> dict:
    """Core pipeline shared by every analysis endpoint.

    Speaker identification + transcription -> summary -> action extraction -> exports.
    Reads audio_path only; the caller owns the file and its cleanup.
    Writes a diagnostic trace of the run (including failures).
    progress(stage, calls=None) is called as each stage starts (optional).
    """
    record = {"filename": filename, "audio_path": audio_path,
              "reasoning_effort": "low" if fast else "default"}
    token = diagnostics.start()
    # Fast mode applies to every AI call of this analysis (and its threads).
    effort_token = use_reasoning_effort("low") if fast else None
    report = progress or (lambda stage, calls=None: None)
    report("starting", calls=diagnostics.current_calls())
    try:
        result = _run_meeting_analysis(audio_path, filename, record, speaker_names or {}, report,
                                       language)
        record["meeting_id"] = result["meeting_id"]
        record["result"] = {
            key: result.get(key)
            for key in (
                "summary", "summary_source", "summary_error",
                "action_items", "action_validation", "addressee_timeline",
                "exports", "export_error",
            )
        }
        return result
    except Exception as error:
        record["pipeline_error"] = str(error)
        raise
    finally:
        if effort_token is not None:
            reset_reasoning_effort(effort_token)
        diagnostics.finish(token, record)


def _run_meeting_analysis(audio_path: str, filename: str, record: dict, speaker_names: dict,
                          report, language: str | None = None) -> dict:
    # One Whisper call serves both the transcript and language detection
    # (previously the audio was uploaded and transcribed twice).
    diarization = dict(run_stage(
        "transcription and speaker identification",
        diarize_audio, audio_path, progress=report, language=language,
    ))
    detected = diarization.pop("language", None)
    transcription = {
        # A language the user chose wins over Whisper's guess.
        "language": MEETING_LANGUAGES[language] if language else detected,
        "language_source": "selected" if language else "detected",
        "segments": diarization.pop("whisper_segments", []),
        "full_text": diarization.pop("whisper_text", ""),
    }
    record["requested_language"] = language or "auto"
    diarization = apply_speaker_names(diarization, speaker_names)
    record["confirmed_speaker_names"] = speaker_names
    record["transcription_language"] = transcription.get("language")
    record["transcription_full_text"] = transcription.get("full_text")
    # Exactly what action extraction receives.
    record["extraction_input_segments"] = diarization.get("segments", [])
    record["extraction_input_indexed_transcript"] = (
        action_extractor.build_indexed_transcript(
            diarization.get("segments", [])
        )
    )
    detected_language = transcription.get("language") or "Russian"
    report("summary")
    # The summary doesn't depend on action extraction: write it in the
    # background while the action items are extracted.
    # Never raises for AI/JSON failures: falls back to a transcript-based summary.
    summary_future = run_in_background(
        run_stage,
        "summarization",
        summarize_meeting_with_status,
        diarization.get("full_text", ""),
        language=detected_language
    )
    report("actions")
    action_result = run_stage(
        "action extraction",
        extract_meeting_actions,
        diarization.get("segments", []),
        meeting_language=detected_language
    )
    summary_result = summary_future.result()
    summary = summary_result["summary"]
    action_items = action_result.get(
        "action_items",
        []
    )
    addressee_timeline = action_result.get("addressee_timeline", {})
    action_validation = action_result.get(
        "validation",
        {
            "valid": False,
            "issues": [
                "Action validation unavailable"
            ]
        }
    )
    meeting_id = uuid.uuid4().hex
    result = {
        "status": "success",
        "meeting_id": meeting_id,
        "filename": filename,
        "transcription": transcription,
        "diarization": diarization,
        "confirmed_speaker_names": speaker_names,
        "summary": summary,
        "summary_source": summary_result["source"],
        "addressee_timeline": addressee_timeline,
        "action_items": action_items,
        "action_validation": action_validation,
    }
    if summary_result["error"]:
        result["summary_error"] = summary_result["error"]
    detected_name = str(transcription.get("language") or "").strip()
    if not language and detected_name.lower() not in SUPPORTED_LANGUAGE_NAMES:
        result["language_warning"] = (
            f"The language was detected as {detected_name or 'unknown'}. "
            "If that's wrong, choose the meeting language and analyze again."
        )
    # Analysis already succeeded; an export failure must not discard it.
    report("exports")
    try:
        result["exports"] = generate_meeting_exports(meeting_id, result)
    except Exception as export_error:
        result["exports"] = None
        result["export_error"] = str(export_error)
    return result


@app.post("/meetings/analyze")
async def analyze_meeting(
    file: UploadFile = File(...),
    speaker_names: str | None = Form(default=None),
    language: str | None = Form(default=None),
    fast: str | None = Form(default=None),
):
    allowed_extensions = (
        ".wav",
        ".mp3",
        ".m4a",
        ".mp4",
        ".webm",
    )
    extension = os.path.splitext(file.filename)[1].lower()
    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type"
        )
    confirmed_names = parse_speaker_names(speaker_names)
    upload_dir = os.path.join(PROJECT_ROOT, "data")
    os.makedirs(upload_dir, exist_ok=True)
    temp_path = os.path.join(
        upload_dir,
        f"meeting_upload_{uuid.uuid4().hex}{extension}"
    )
    try:
        with open(temp_path, "wb") as buffer:
            buffer.write(await file.read())
        # Run in a worker thread: the pipeline blocks for minutes and must not
        # freeze the server (health checks, downloads, other requests).
        return await run_in_threadpool(
            run_meeting_analysis, temp_path, file.filename, confirmed_names,
            language=parse_language(language), fast=parse_fast(fast),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/meetings/live/upload")
async def upload_live_recording(file: UploadFile = File(...)):
    """Receive a finished browser recording and store it. No AI processing."""
    content_type = (file.content_type or "").strip().lower()
    base_type = content_type.split(";", 1)[0].strip()
    extension = LIVE_RECORDING_TYPES.get(base_type)
    if extension is None:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported recording type: {content_type or 'unknown'}"
        )

    # The client filename is never used, so it cannot influence the save path.
    recording_id = uuid.uuid4().hex
    filename = f"live_{recording_id}{extension}"
    os.makedirs(LIVE_RECORDINGS_DIR, exist_ok=True)
    path = os.path.join(LIVE_RECORDINGS_DIR, filename)

    size_bytes = 0
    try:
        with open(path, "wb") as buffer:
            while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                size_bytes += len(chunk)
                if size_bytes > LIVE_RECORDING_MAX_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Recording is too large."
                    )
                buffer.write(chunk)
        if size_bytes == 0:
            raise HTTPException(
                status_code=400,
                detail="Recording is empty."
            )
    except BaseException:
        if os.path.exists(path):
            os.remove(path)
        raise

    return {
        "status": "received",
        "recording_id": recording_id,
        "filename": filename,
        "content_type": content_type,
        "size_bytes": size_bytes,
    }


def find_live_recording(recording_id: str) -> str:
    """Resolve a recording id to its saved file; the client never sends a path."""
    if not MEETING_ID_PATTERN.match(recording_id):
        raise HTTPException(status_code=404, detail="Recording not found")
    for extension in sorted(set(LIVE_RECORDING_TYPES.values())):
        path = os.path.join(LIVE_RECORDINGS_DIR, f"live_{recording_id}{extension}")
        if os.path.isfile(path):
            return path
    raise HTTPException(status_code=404, detail="Recording not found")


# Plain def: FastAPI runs the blocking AI calls in a worker thread.
@app.post("/meetings/live/{recording_id}/analyze")
def analyze_live_recording(
    recording_id: str,
    options: dict | None = Body(default=None),
):
    if options is not None and not isinstance(options, dict):
        raise HTTPException(status_code=400, detail="Request body must be an object")
    confirmed_names = parse_speaker_names((options or {}).get("speaker_names"))
    language = parse_language((options or {}).get("language"))
    path = find_live_recording(recording_id)
    try:
        # The saved recording is analyzed in place and kept afterwards.
        result = run_meeting_analysis(path, os.path.basename(path), confirmed_names,
                                      language=language,
                                      fast=parse_fast((options or {}).get("fast")))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    result["recording_id"] = recording_id
    return result


# ---------------------------------------------------------------------------
# Background analysis jobs: start, then poll for progress and the result.
# The browser never holds one request open for minutes, and sees each stage.
# ---------------------------------------------------------------------------

JOB_STAGES = ["speakers", "transcription", "summary", "actions", "exports"]
JOB_STAGE_LABELS = {
    "queued": "Waiting to start",
    "starting": "Starting",
    "speakers": "Identifying speakers",
    "transcription": "Transcribing audio",
    "summary": "Writing the summary",
    "actions": "Summarizing and extracting action items",
    "exports": "Creating PDF and DOCX",
}
JOBS: dict = {}
JOBS_LOCK = threading.Lock()
MAX_KEPT_JOBS = 50
ALLOWED_UPLOAD_EXTENSIONS = (".wav", ".mp3", ".m4a", ".mp4", ".webm")


def _job_view(job: dict) -> dict:
    stage = job["stage"]
    calls = job.get("_calls")
    view = {
        "job_id": job["job_id"],
        "status": job["status"],
        "filename": job["filename"],
        "stage": stage,
        "stage_label": JOB_STAGE_LABELS.get(stage, stage),
        "stage_index": JOB_STAGES.index(stage) + 1 if stage in JOB_STAGES else 0,
        "stage_count": len(JOB_STAGES),
        "elapsed_seconds": round((job.get("finished_at") or time.time()) - job["created_at"], 1),
        "ai_calls": len(calls) if calls is not None else None,
    }
    if job["status"] == "done":
        view["result"] = job["result"]
    if job["status"] == "error":
        view["error"] = job["error"]
    return view


def _set_job(job_id: str, **fields):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is not None:
            job.update(fields)


def _run_job(job_id: str, audio_path: str, filename: str, speaker_names: dict,
             delete_after: bool, language: str | None = None, fast: bool = False):
    def progress(stage, calls=None):
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job is None:
                return
            if calls is not None:
                job["_calls"] = calls
            job["stage"] = stage
            job["status"] = "running"

    try:
        result = run_meeting_analysis(audio_path, filename, speaker_names, progress=progress,
                                      language=language, fast=fast)
        _set_job(job_id, status="done", result=result, finished_at=time.time())
    except Exception as error:
        _set_job(job_id, status="error", error=str(error), finished_at=time.time())
    finally:
        if delete_after and os.path.exists(audio_path):
            os.remove(audio_path)


def _start_job(audio_path: str, filename: str, speaker_names: dict, delete_after: bool,
               language: str | None = None, fast: bool = False) -> dict:
    job_id = uuid.uuid4().hex
    job = {
        "job_id": job_id,
        "status": "queued",
        "stage": "queued",
        "filename": filename,
        "created_at": time.time(),
        "_calls": None,
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
        # Forget the oldest finished jobs.
        finished = [j for j in JOBS.values() if j["status"] in ("done", "error")]
        for old in sorted(finished, key=lambda j: j["created_at"])[:max(0, len(JOBS) - MAX_KEPT_JOBS)]:
            JOBS.pop(old["job_id"], None)
    threading.Thread(
        target=_run_job,
        args=(job_id, audio_path, filename, speaker_names, delete_after, language, fast),
        name=f"meeting-job-{job_id[:8]}",
        daemon=True,
    ).start()
    with JOBS_LOCK:
        return _job_view(JOBS[job_id])


@app.post("/meetings/jobs")
async def start_analysis_job(
    file: UploadFile = File(...),
    speaker_names: str | None = Form(default=None),
    language: str | None = Form(default=None),
    fast: str | None = Form(default=None),
):
    """Upload a recording and start analyzing it in the background."""
    extension = os.path.splitext(file.filename or "")[1].lower()
    if extension not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported file type")
    confirmed_names = parse_speaker_names(speaker_names)
    meeting_language = parse_language(language)
    upload_dir = os.path.join(PROJECT_ROOT, "data")
    os.makedirs(upload_dir, exist_ok=True)
    temp_path = os.path.join(upload_dir, f"meeting_upload_{uuid.uuid4().hex}{extension}")
    size = 0
    try:
        with open(temp_path, "wb") as buffer:
            while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                size += len(chunk)
                if size > LIVE_RECORDING_MAX_BYTES:
                    raise HTTPException(status_code=413, detail="Recording is too large.")
                buffer.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    except BaseException:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise
    return _start_job(temp_path, file.filename, confirmed_names, delete_after=True,
                      language=meeting_language, fast=parse_fast(fast))


@app.post("/meetings/live/{recording_id}/jobs")
def start_live_analysis_job(recording_id: str, options: dict | None = Body(default=None)):
    """Start analyzing an already-uploaded live recording in the background."""
    if options is not None and not isinstance(options, dict):
        raise HTTPException(status_code=400, detail="Request body must be an object")
    confirmed_names = parse_speaker_names((options or {}).get("speaker_names"))
    language = parse_language((options or {}).get("language"))
    path = find_live_recording(recording_id)
    view = _start_job(path, os.path.basename(path), confirmed_names, delete_after=False,
                      language=language, fast=parse_fast((options or {}).get("fast")))
    view["recording_id"] = recording_id
    return view


@app.get("/meetings/jobs/{job_id}")
def get_analysis_job(job_id: str):
    """Progress of a background analysis; includes the result when done."""
    if not MEETING_ID_PATTERN.match(job_id):
        raise HTTPException(status_code=404, detail="Job not found")
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(
                status_code=404,
                detail="Job not found. The backend may have restarted; please analyze again.",
            )
        return _job_view(job)


def download_export(meeting_id: str, export_format: str):
    if not MEETING_ID_PATTERN.match(meeting_id):
        raise HTTPException(status_code=404, detail="Meeting not found")
    path = export_path(meeting_id, export_format)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Export not found")
    return FileResponse(
        path,
        media_type=EXPORT_FORMATS[export_format],
        filename=export_filename(meeting_id, export_format),
    )


@app.get("/meetings/{meeting_id}/download/docx")
def download_docx(meeting_id: str):
    return download_export(meeting_id, "docx")


@app.get("/meetings/{meeting_id}/download/pdf")
def download_pdf(meeting_id: str):
    return download_export(meeting_id, "pdf")


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):

    allowed_extensions = {
        ".wav",
        ".mp3",
        ".m4a",
        ".mp4",
        ".webm"
    }

    extension = os.path.splitext(file.filename)[1].lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type."
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension
        ) as temp_file:

            shutil.copyfileobj(file.file, temp_file)
            temp_path = temp_file.name

        result = await run_in_threadpool(transcribe_audio, temp_path)

        return {
            "status": "success",
            "filename": file.filename,
            "transcription": result
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/diarize")
async def diarize(file: UploadFile = File(...)):
    allowed_extensions = {".wav", ".mp3", ".m4a", ".mp4", ".webm"}
    extension = os.path.splitext(file.filename)[1].lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type."
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension
        ) as temp_file:
            shutil.copyfileobj(file.file, temp_file)
            temp_path = temp_file.name

        result = await run_in_threadpool(diarize_audio, temp_path)

        return {
            "status": "success",
            "filename": file.filename,
            "diarization": result
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
