"""Meeting transcription and speaker diarization (Groq Whisper + pyannote).

Speaker count is estimated automatically unless an optional, explicit hint is
provided. This module preserves the original diarize_audio(file_path) API.
"""

import os
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import soundfile as sf
import torch
from dotenv import load_dotenv
from groq import Groq
from pyannote.audio import Pipeline

load_dotenv()


@lru_cache(maxsize=1)
def _get_groq_client():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is missing from your .env file")
    return Groq(api_key=key)


@lru_cache(maxsize=1)
def _get_diarization_pipeline():
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is missing from your .env file")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1",
        token=token,
    )
    # Same model and settings; an NVIDIA GPU just runs it much faster.
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
        print("Speaker diarization: using GPU (CUDA).")
    else:
        # Use every CPU core for the speaker model.
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        print(f"Speaker diarization: using CPU ({torch.get_num_threads()} threads, no CUDA GPU found).")
    # Bigger batches = fewer, larger steps through the audio (faster, same result).
    batch = int(os.getenv("MEETINGAI_DIARIZATION_BATCH", "16") or 16)
    for attr in ("segmentation_batch_size", "embedding_batch_size"):
        if hasattr(pipeline, attr):
            try:
                setattr(pipeline, attr, batch)
            except Exception as exc:  # older/newer pyannote may not allow it
                print(f"Speaker diarization: could not set {attr}: {exc}")
    return pipeline


def preload_diarization_pipeline():
    """Load the speaker model in the background when the server starts,
    so the first meeting doesn't wait for it."""
    if os.getenv("MEETINGAI_PRELOAD", "1") == "0":
        return

    def _load():
        started = time.time()
        try:
            _get_diarization_pipeline()
            print(f"Speaker model preloaded in {time.time() - started:.1f}s - ready.")
        except Exception as exc:
            print(f"Speaker model preload failed (it will load on first use): {exc}")

    threading.Thread(target=_load, daemon=True, name="preload-diarization").start()


def _default_speaker_hint():
    """Optional MEETINGAI_NUM_SPEAKERS=2 in .env when you know the count."""
    raw = (os.getenv("MEETINGAI_NUM_SPEAKERS") or "").strip()
    return int(raw) if raw.isdigit() and int(raw) > 0 else None


def get_value(obj, key):
    """Support both dict and object-style Groq transcription segments."""
    if isinstance(obj, dict):
        return obj[key]
    return getattr(obj, key)


def _load_audio(file_path):
    """Read with SoundFile, falling back to FFmpeg for M4A/MP4/WebM/etc.

    The conversion is ONLY for local pyannote processing; Groq still receives
    the original file. No audio data is written to a permanent location.
    """
    try:
        return sf.read(file_path, dtype="float32", always_2d=True)
    except (RuntimeError, OSError) as original_error:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError(
                "Cannot decode this recording with SoundFile. Install FFmpeg "
                "and make sure 'ffmpeg' is available in PATH to process "
                "M4A, MP4, WebM and other compressed formats."
            ) from original_error

        with tempfile.TemporaryDirectory(prefix="meeting_diarization_") as tmp:
            wav_path = os.path.join(tmp, "converted.wav")
            completed = subprocess.run(
                [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                 "-y", "-i", os.fspath(file_path), "-ac", "1", "-ar", "16000",
                 wav_path],
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode != 0:
                detail = (completed.stderr or "FFmpeg could not decode the recording").strip()
                raise RuntimeError(f"Audio conversion failed: {detail[:500]}")
            return sf.read(wav_path, dtype="float32", always_2d=True)


def _speaker_turns_from_result(diarization):
    """Read speaker turns from the pyannote Community-1 output."""
    annotation = getattr(diarization, "speaker_diarization", diarization)
    turns = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        turns.append({
            "speaker": str(speaker),
            "start": float(turn.start),
            "end": float(turn.end),
        })
    return turns


def _best_speaker(start, end, speaker_turns):
    """Choose the speaker with the greatest total overlap with this segment.

    If no diarization turn overlaps, return UNKNOWN rather than guessing.
    Whisper segments can span two voices, so this is an approximation.
    """
    overlap_by_speaker = {}
    for turn in speaker_turns:
        overlap = max(0.0, min(end, turn["end"]) - max(start, turn["start"]))
        if overlap > 0:
            name = turn["speaker"]
            overlap_by_speaker[name] = overlap_by_speaker.get(name, 0.0) + overlap
    if not overlap_by_speaker:
        return "UNKNOWN"
    return max(overlap_by_speaker, key=overlap_by_speaker.get)


def _speaker_options(num_speakers=None, min_speakers=None, max_speakers=None):
    """Validate optional hints. By default, pass NO speaker-count constraint."""
    values = (num_speakers, min_speakers, max_speakers)
    if any(v is not None and (type(v) is not int or v < 1) for v in values):
        raise ValueError("Speaker-count hints must be positive integers")
    if num_speakers is not None and (min_speakers is not None or max_speakers is not None):
        raise ValueError("Use either num_speakers OR min/max speaker hints")
    if min_speakers is not None and max_speakers is not None and min_speakers > max_speakers:
        raise ValueError("min_speakers cannot exceed max_speakers")
    if num_speakers is not None:
        return {"num_speakers": num_speakers}
    options = {}
    if min_speakers is not None:
        options["min_speakers"] = min_speakers
    if max_speakers is not None:
        options["max_speakers"] = max_speakers
    return options


def _speech_overlap_seconds(start, end, speaker_turns):
    """Count union of pyannote speech intervals inside a Whisper segment."""
    intervals = sorted(
        (max(start, turn["start"]), min(end, turn["end"]))
        for turn in speaker_turns
        if min(end, turn["end"]) > max(start, turn["start"])
    )
    total = 0.0
    right = None
    left = None
    for a, b in intervals:
        if right is None:
            left, right = a, b
        elif a <= right:
            right = max(right, b)
        else:
            total += right - left
            left, right = a, b
    if right is not None:
        total += right - left
    return total


def _transcribe_short_chunks(audio, sample_rate, start, end, lang_code,
                             speaker_turns, chunk_seconds=10.0):
    """Transcribe short sub-windows; return absolute-time, timed segments.

    Only audio from the suspicious window is uploaded. This helper never
    fabricates missing speech or uses a language model to fill in words.
    """
    recovered = []
    warnings = []
    successful_chunks = 0
    attempted_chunks = 0
    offset = start
    while offset < end - 0.05:
        chunk_end = min(end, offset + chunk_seconds)
        a = max(0, int(round(offset * sample_rate)))
        b = min(len(audio), int(round(chunk_end * sample_rate)))
        if b <= a:
            break
        chunk = audio[a:b]
        # Avoid spending Groq tokens on silence. The pyannote overlap check
        # is combined with signal energy because diarization can miss speech.
        import numpy as np
        rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))
        speech_seconds = _speech_overlap_seconds(offset, chunk_end, speaker_turns)
        if speech_seconds < 0.5 and rms < 0.001:
            warnings.append(f"Skipped silent ASR chunk {offset:.1f}-{chunk_end:.1f}s")
            offset = chunk_end
            continue
        attempted_chunks += 1
        try:
            with tempfile.TemporaryDirectory(prefix="meeting_asr_chunk_") as folder:
                wav_path = os.path.join(folder, "chunk.wav")
                sf.write(wav_path, chunk, sample_rate)
                with open(wav_path, "rb") as f:
                    response = _get_groq_client().audio.transcriptions.create(
                        file=("chunk.wav", f.read()),
                        model="whisper-large-v3",
                        response_format="verbose_json",
                        temperature=0.0,
                        language=lang_code,
                        timestamp_granularities=["segment"],
                    )
            valid = []
            for seg in get_value(response, "segments") or []:
                try:
                    local_start = float(get_value(seg, "start"))
                    local_end = float(get_value(seg, "end"))
                    text = str(get_value(seg, "text") or "").strip()
                except (KeyError, AttributeError, TypeError, ValueError):
                    continue
                length = chunk_end - offset
                # Reject out-of-window timestamps instead of associating
                # recovered text with the wrong speaker or time interval.
                if not text or local_end <= local_start or local_start >= length + 0.2:
                    continue
                absolute_start = offset + max(0.0, local_start)
                absolute_end = offset + min(length, local_end)
                if absolute_end <= absolute_start:
                    continue
                valid.append({
                    "start": round(absolute_start, 2),
                    "end": round(absolute_end, 2),
                    "text": text,
                })
            if valid:
                recovered.extend(valid)
                successful_chunks += 1
            else:
                warnings.append(f"No timed speech recovered from {offset:.1f}-{chunk_end:.1f}s")
        except Exception as error:
            message = str(error).lower()
            if "429" in message or "rate_limit" in message or "rate limit" in message:
                warnings.append("ASR chunk recovery stopped: Groq rate limit reached")
                break
            warnings.append(
                f"ASR chunk {offset:.1f}-{chunk_end:.1f}s failed: {type(error).__name__}"
            )
        offset = chunk_end

    recovered.sort(key=lambda seg: (seg["start"], seg["end"]))
    # Adjacent chunks can occasionally repeat a full sentence. Only remove
    # identical long repeats that overlap in time, not ordinary repeated words.
    unique = []
    for seg in recovered:
        if (unique and seg["start"] < unique[-1]["end"]
                and len(seg["text"].split()) >= 5
                and seg["text"].casefold() == unique[-1]["text"].casefold()):
            continue
        unique.append(seg)
    return unique, successful_chunks, attempted_chunks, warnings


def _recover_sparse_segments(transcription_segments, audio, sample_rate,
                             speaker_turns, language):
    """Retry sparse, speech-filled Kazakh/Russian ASR segments in 10s chunks.

    A long Whisper segment containing only a greeting may hide multiple
    speakers and commitments. We do not rerun the entire meeting or the
    original 30s window. Only one suspicious window is retried per meeting
    (at most three calls for a 30s window) to conserve free Groq quota.
    Keep the original segment when short-chunk output is insufficient.
    """
    language = str(language or "").strip().casefold()
    lang_code = ("kk" if language in ("kazakh", "kk") else
                 "ru" if language in ("russian", "ru") else None)
    if not lang_code:
        return transcription_segments, []
    warnings = []
    result = []
    retries = 0
    for item in transcription_segments:
        start = float(get_value(item, "start"))
        end = float(get_value(item, "end"))
        original_text = str(get_value(item, "text") or "").strip()
        duration = end - start
        spoken = _speech_overlap_seconds(start, end, speaker_turns)
        suspicious = (
            retries < 1 and 18 <= duration <= 40
            and len(original_text.split()) <= 7
            and spoken >= 8.0
        )
        if not suspicious:
            result.append({"start": start, "end": end, "text": original_text})
            continue
        retries += 1
        warnings.append(
            f"Sparse ASR window {start:.1f}-{end:.1f}s; trying 10s sub-chunks"
        )
        recovered, chunks_ok, chunks_attempted, chunk_warnings = _transcribe_short_chunks(
            audio, sample_rate, start, end, lang_code, speaker_turns
        )
        warnings.extend(chunk_warnings)
        recovered_words = sum(len(seg["text"].split()) for seg in recovered)
        # Require meaningful text from at least two distinct chunks. This is
        # a conservative sanity check, not proof that ASR words are correct.
        if chunks_ok >= 2 and recovered_words >= len(original_text.split()) + 6:
            result.extend(recovered)
            warnings.append(
                f"Recovered {len(recovered)} timed segments from "
                f"{chunks_ok}/{chunks_attempted} short chunks "
                f"for {start:.1f}-{end:.1f}s; verify transcript manually"
            )
        else:
            result.append({"start": start, "end": end, "text": original_text})
            warnings.append(
                f"No reliable short-chunk ASR recovery for {start:.1f}-{end:.1f}s; "
                "original segment retained for manual review"
            )
    return result, warnings


def diarize_audio(
    file_path: str,
    *,
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    progress=None,
    language: str | None = None,
):
    """Transcribe with Groq and identify speakers locally with pyannote.

    Default: pyannote estimates the speaker count automatically.
    Optional hints are for cases where the participant count is known.
    Existing calls to diarize_audio(file_path) continue to work unchanged.
    """
    if num_speakers is None and min_speakers is None and max_speakers is None:
        num_speakers = _default_speaker_hint()
    options = _speaker_options(num_speakers, min_speakers, max_speakers)
    report = progress or (lambda stage: None)

    # language: ISO code ("en", "ru", "kk") chosen by the user, or None to let
    # Whisper detect it. Detection can fail on short or quiet recordings.
    language_option = {"language": language} if language else {}

    def _transcribe():
        started = time.time()
        with open(file_path, "rb") as audio_file:
            result = _get_groq_client().audio.transcriptions.create(
                file=(os.path.basename(file_path), audio_file.read()),
                model="whisper-large-v3",
                response_format="verbose_json",
                temperature=0.0,
                timestamp_granularities=["segment"],
                **language_option,
            )
        print(f"Whisper transcription (Groq) finished in {time.time() - started:.1f}s.")
        return result

    # Whisper runs in Groq's cloud while pyannote runs on this computer,
    # so do both at the same time instead of one after the other.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper") as pool:
        transcription_future = pool.submit(_transcribe)

        report("speakers")
        print("Starting speaker identification...")
        started = time.time()
        audio, sample_rate = _load_audio(file_path)
        if sample_rate <= 0 or len(audio) == 0:
            raise ValueError("Audio recording is empty or has an invalid sample rate")
        waveform = torch.from_numpy(audio.T.copy())
        with torch.inference_mode():
            diarization = _get_diarization_pipeline()(
                {"waveform": waveform, "sample_rate": sample_rate},
                **options,
            )
        speaker_turns = _speaker_turns_from_result(diarization)
        speaker_count = len({turn["speaker"] for turn in speaker_turns})
        print(f"Speaker diarization completed in {time.time() - started:.1f}s: "
              f"{speaker_count} detected speaker(s), {len(audio) / sample_rate:.0f}s of audio.")

        report("transcription")
        print("Waiting for the transcript...")
        transcription = transcription_future.result()

    raw_segments, recovery_warnings = _recover_sparse_segments(
        get_value(transcription, "segments") or [], audio, sample_rate,
        speaker_turns, getattr(transcription, "language", None),
    )
    segments = []
    for item in raw_segments:
        start = float(get_value(item, "start"))
        end = float(get_value(item, "end"))
        text = str(get_value(item, "text") or "").strip()
        if end <= start or not text:
            continue
        segments.append({
            "speaker": _best_speaker(start, end, speaker_turns),
            "start": round(start, 2),
            "end": round(end, 2),
            "text": text,
        })

    # Whisper's own output, so callers don't need a second transcription call.
    whisper_segments = []
    for item in get_value(transcription, "segments") or []:
        try:
            whisper_segments.append({
                "start": round(float(get_value(item, "start")), 2),
                "end": round(float(get_value(item, "end")), 2),
                "text": str(get_value(item, "text") or "").strip(),
            })
        except (KeyError, AttributeError, TypeError, ValueError):
            continue

    print("Meeting transcription completed!")
    return {
        "full_text": " ".join(s["text"] for s in segments).strip(),
        "segments": segments,
        "detected_speaker_count": speaker_count,
        "transcription_recovery_warnings": recovery_warnings,
        "language": getattr(transcription, "language", None),
        "whisper_segments": whisper_segments,
        "whisper_text": str(getattr(transcription, "text", "") or "").strip(),
    }
