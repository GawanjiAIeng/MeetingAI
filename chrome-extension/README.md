# MeetingAI Chrome extension (Manifest V3)

Records a meeting tab (plus, optionally, your microphone) and sends it to the
MeetingAI backend. You get back a summary, action items and PDF/DOCX minutes.

**Load:** chrome://extensions → Developer mode → Load unpacked → this folder.
The backend must be running at http://127.0.0.1:8000 (change it under ⚙ in the popup).

| File | Role |
|---|---|
| `manifest.json` | Permissions: tabCapture, offscreen, storage, activeTab; host access to localhost |
| `background.js` | Service worker. Keeps the session state (idle → recording → uploading → analyzing → done/error), the toolbar badge and the offscreen document |
| `offscreen.html/.js` | Hidden page that captures tab and mic audio, records WebM/Opus, uploads it (`/meetings/live/upload`) and analyzes it (`/meetings/live/{id}/analyze`) |
| `popup.html/.js` | Toolbar popup: start/stop recording, progress, latest meeting, settings |
| `report.html/.js` | Full report page: upload a file, recent meetings, summary, actions, transcript |
| `permission.html/.js` | One-time microphone permission (offscreen pages can't prompt) |
| `shared/api.js` | Backend calls + storage helpers |
| `shared/render.js` | Safe DOM rendering of results (text only, never HTML) |
| `shared/styles.css` | Same design system as the web app |
| `icons/` | Toolbar icons and logo |
