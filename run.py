"""Start MeetingAI (backend + web app) with one command.

    python run.py              start both, open the browser
    python run.py --no-browser start both, don't open the browser
    python run.py --reload     restart the backend when you edit Python files
    python run.py --profile "Profile 1"   open in a specific Chrome profile

Press Ctrl+C to stop both.
"""

import argparse
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
BACKEND_URL = "http://127.0.0.1:8000"
WEB_URL = "http://localhost:5173"
WINDOWS = os.name == "nt"

# Which Chrome profile (Google account) to open the app in.
# Find the name at chrome://version -> "Profile Path" -> the last folder,
# for example "Default", "Profile 1" or "Profile 2". Leave "" for the last used one.
CHROME_PROFILE = ""


def say(msg):
    print(f"[run] {msg}", flush=True)


def find_chrome():
    """Find Google Chrome so the app opens there (the extension lives in Chrome)."""
    if WINDOWS:
        candidates = [
            Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Google/Chrome/Application/chrome.exe",
            Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "Google/Chrome/Application/chrome.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Google/Chrome/Application/chrome.exe",
        ]
        for c in candidates:
            if c.is_file():
                return str(c)
    elif sys.platform == "darwin":
        mac = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        if mac.exists():
            return str(mac)
    return shutil.which("chrome") or shutil.which("google-chrome") or shutil.which("chromium")


def open_browser(url, profile=""):
    chrome = find_chrome()
    if chrome:
        cmd = [chrome]
        if profile:
            cmd.append(f"--profile-directory={profile}")
        subprocess.Popen(cmd + [url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        say("Opened in Google Chrome" + (f" (profile: {profile})." if profile else "."))
    else:
        say("Google Chrome not found, opening your default browser instead.")
        webbrowser.open(url)


def find_python():
    """Prefer the project's .venv so packages are found, otherwise this Python."""
    for p in (ROOT / ".venv" / "Scripts" / "python.exe", ROOT / ".venv" / "bin" / "python"):
        if p.exists():
            return str(p)
    say("No .venv folder found, using this Python: " + sys.executable)
    return sys.executable


def find_npm():
    npm = shutil.which("npm.cmd" if WINDOWS else "npm") or shutil.which("npm")
    if not npm:
        sys.exit("[run] Node.js (npm) was not found. Install Node.js 20+ from nodejs.org, then reopen VS Code.")
    return npm


def port_busy(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def check_setup():
    if not (ROOT / ".env").exists():
        say("WARNING: no .env file next to run.py. Add GROQ_API_KEY and HF_TOKEN, or analysis will fail.")
    if not shutil.which("ffmpeg"):
        say("WARNING: FFmpeg not found. Browser recordings may fail to decode (install: winget install Gyan.FFmpeg).")
    for port, name in ((8000, "backend"), (5173, "web app")):
        if port_busy(port):
            sys.exit(f"[run] Port {port} ({name}) is already in use. Close the old terminal or app that uses it, then try again.")


def start(cmd, cwd, name):
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", FORCE_COLOR="1")
    kwargs = dict(cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **kwargs)

    def pump():
        for raw in iter(proc.stdout.readline, b""):
            line = raw.decode("utf-8", errors="replace").rstrip()
            print(f"[{name}] {line}", flush=True)

    threading.Thread(target=pump, daemon=True).start()
    return proc


def stop(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        if WINDOWS:
            # npm starts node as a child process; /T stops the whole tree.
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            os.killpg(proc.pid, 15)
        proc.wait(timeout=10)
    except Exception:
        proc.kill()


def wait_for(url, seconds, procs):
    end = time.time() + seconds
    while time.time() < end:
        if any(p.poll() is not None for p in procs):
            return False
        try:
            with urllib.request.urlopen(url, timeout=2):
                return True
        except Exception:
            time.sleep(1)
    return False


def main():
    ap = argparse.ArgumentParser(description="Start the MeetingAI backend and web app.")
    ap.add_argument("--no-browser", action="store_true", help="don't open the browser")
    ap.add_argument("--reload", action="store_true", help="auto-restart the backend on code changes")
    ap.add_argument("--profile", default=CHROME_PROFILE,
                    help='Chrome profile folder, e.g. "Profile 1" (see chrome://version)')
    args = ap.parse_args()

    check_setup()
    python, npm = find_python(), find_npm()

    if not (FRONTEND / "node_modules").exists():
        say("First run: installing web app packages (npm install)...")
        if subprocess.run([npm, "install"], cwd=FRONTEND).returncode != 0:
            sys.exit("[run] npm install failed. Read the error above.")

    backend_cmd = [python, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"]
    if args.reload:
        backend_cmd.append("--reload")

    backend = web = None
    try:
        say("Starting backend on " + BACKEND_URL)
        backend = start(backend_cmd, ROOT, "backend")
        say("Starting web app on " + WEB_URL)
        web = start([npm, "run", "dev"], FRONTEND, "web")

        if wait_for(BACKEND_URL + "/health", 120, [backend, web]) and wait_for(WEB_URL, 60, [backend, web]):
            say("")
            say("MeetingAI is running:  " + WEB_URL)
            say("Backend API docs:      " + BACKEND_URL + "/docs")
            say("Press Ctrl+C to stop both.")
            say("")
            if not args.no_browser:
                open_browser(WEB_URL, args.profile)
        else:
            say("Something did not start. Read the [backend] and [web] lines above for the error.")

        # Keep running until Ctrl+C, or until one of the two stops by itself.
        while backend.poll() is None and web.poll() is None:
            time.sleep(0.5)
        which = "backend" if backend.poll() is not None else "web app"
        say(f"The {which} stopped, so stopping everything. Read the lines above for the reason.")
    except KeyboardInterrupt:
        say("Stopping...")
    finally:
        stop(web)
        stop(backend)
        say("Stopped.")


if __name__ == "__main__":
    main()
