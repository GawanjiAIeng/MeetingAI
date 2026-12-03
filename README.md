# MeetingAI — Automated Meeting Minutes

Turn a meeting recording into a speaker-labeled transcript, a clear summary, and an organized list of action items. MeetingAI combines a React web app, a FastAPI service, AI-powered transcription and analysis, and an optional Chrome extension for recording browser meetings.

> **Privacy note:** Meeting audio is sent to Groq for transcription. Speaker diarization runs locally with pyannote, while the configured AI services process meeting content to produce summaries and action items. Only analyze recordings you are authorized to process, and make sure participants have given any consent required in your location or organization.

## What you can do

- Upload a meeting recording or record a live meeting in the web app.
- Capture browser-tab audio with the optional Chrome extension, with an optional microphone recording.
- Generate a timestamped transcript with speaker labels.
- Create concise meeting notes and extract tasks, owners, and deadlines.
- Review analysis progress and download minutes as PDF or DOCX.
- Work with multilingual meetings, including English, Russian, and Kazakh content.

## How it works

```text
Recording
   │
   ├── Groq Whisper ───────────────> Timestamped transcription
   │
   └── Local pyannote pipeline ────> Speaker diarization
                    │
                    ▼
             Meeting analysis
              ├─ Summary
              ├─ Action items, owners, deadlines
              └─ Transcript with speaker labels
                    │
                    ▼
                 PDF / DOCX
```

The React app communicates with the FastAPI backend through Vite's `/api` development proxy. The browser extension talks to the local backend directly.

## Tech stack

| Area | Technologies |
|---|---|
| Web app | React, Vite |
| API | Python, FastAPI, Uvicorn |
| Transcription | Groq Whisper (`whisper-large-v3`) |
| Speaker diarization | pyannote.audio, PyTorch |
| Minutes export | python-docx, ReportLab |
| Browser capture | Chrome Extension Manifest V3 |

## Requirements

- Python 3.11 recommended
- Node.js 20.19+ or 22.12+
- FFmpeg available on `PATH` (needed for browser recordings and formats such as WebM, M4A, and MP4)
- A Groq API key
- A Hugging Face access token with access to `pyannote/speaker-diarization-community-1`; accept the model's conditions on Hugging Face first

The diarization model runs on the CPU by default and uses CUDA automatically when a compatible NVIDIA GPU and PyTorch installation are available.

## Quick start

### 1. Configure credentials

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
HF_TOKEN=your_huggingface_access_token
```

Keep `.env` private; it is excluded from Git.

### 2. Install backend dependencies

From the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Install FFmpeg

On Windows:

```powershell
winget install Gyan.FFmpeg
```

On macOS with Homebrew:

```bash
brew install ffmpeg
```

On Debian/Ubuntu:

```bash
sudo apt update && sudo apt install ffmpeg
```

Restart your terminal after installation and confirm `ffmpeg -version` works.

### 4. Install frontend dependencies

```powershell
cd frontend
npm ci
cd ..
```

### 5. Start MeetingAI

From the project root:

```powershell
python run.py
```

This starts the API and web app, waits for both services, and opens the app in your browser. Use `python run.py --no-browser` to keep the browser closed, or `python run.py --reload` to auto-restart the backend when Python files change.

| Service | Address |
|---|---|
| Web app | http://localhost:5173 |
| API health | http://127.0.0.1:8000/health |
| Interactive API docs | http://127.0.0.1:8000/docs |

### Run the services separately

Backend (project root):

```powershell
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Frontend (another terminal):

```powershell
cd frontend
npm run dev
```

## Chrome extension (optional)

1. Start the backend.
2. In Chrome, open `chrome://extensions` and enable **Developer mode**.
3. Select **Load unpacked** and choose this project's `chrome-extension` folder.
4. Open a supported meeting tab and use the MeetingAI toolbar button to start or stop recording.

The extension can capture tab audio and can request microphone access for your voice. Chrome does not allow tab capture on restricted pages such as `chrome://` pages. Use recording features only with the appropriate participant consent.

## API overview

The FastAPI interactive documentation at `http://127.0.0.1:8000/docs` lists request and response schemas. Main routes include:

| Route | Purpose |
|---|---|
| `GET /health` | Check backend availability |
| `POST /meetings/jobs` | Start an analysis job for an uploaded recording |
| `GET /meetings/jobs/{job_id}` | Get analysis job status and results |
| `POST /meetings/live/upload` | Upload a live browser recording |
| `POST /meetings/live/{recording_id}/jobs` | Start analysis of a live recording |
| `GET /meetings/{meeting_id}/download/pdf` | Download PDF minutes |
| `GET /meetings/{meeting_id}/download/docx` | Download DOCX minutes |

## Project layout

```text
backend/             FastAPI API and meeting-processing pipeline
frontend/            React + Vite web application
chrome-extension/    Chrome Manifest V3 tab-recording extension
tests/               Offline regression tests
requirements.txt     Python dependencies
run.py               Starts backend and frontend together
```

## Troubleshooting

- **Backend reports a missing API key:** confirm `.env` is in the project root and contains `GROQ_API_KEY` and `HF_TOKEN`.
- **Hugging Face returns an access error:** accept the model conditions for `pyannote/speaker-diarization-community-1` with the account associated with your token.
- **WebM/M4A/MP4 cannot be decoded:** install FFmpeg, verify it is on `PATH`, and restart the terminal.
- **The app says the backend is offline:** confirm the API is running on port `8000` and visit `/health`.
- **A port is already in use:** stop the process using port `8000` or `5173`, then run `python run.py` again.
- **The first analysis is slow:** pyannote may need to download and load its model the first time.

## License

No license file is included yet. All rights reserved unless the repository owner adds a license that states otherwise.
