# Autonomous AI Meeting Assistant with HITL Approval

A full-stack AI Meeting Assistant built with **Python**, **LangChain**, **LangGraph**, **FastAPI**, **Streamlit**, **SQLite**, **OpenRouter**, and real **Google Calendar & Gmail APIs**.

Read-only/safe tools (`check_calendar_availability`, `draft_email`) run automatically. Sensitive side-effecting tools (`create_calendar_event`, `send_email`) pause via LangGraph **Human-in-the-Loop (HITL)** middleware so you can **Approve**, **Edit & Approve**, or **Reject** them before execution.

---

## Project Structure

```text
AutomateGmail/
├── backend/
│   ├── __init__.py
│   ├── tools.py        # Google OAuth 2.0 helper + Calendar & Gmail LangChain tools
│   ├── agent.py        # OpenRouter LLM + SqliteSaver + HumanInTheLoopMiddleware
│   └── api.py          # FastAPI server (/health, /chat, /resume)
├── frontend/
│   └── app.py          # Streamlit chat UI with thread_id persistence & HITL cards
├── scripts/
│   ├── __init__.py
│   └── inspect_db.py   # Inspect SQLite checkpoints, tool calls & HITL interrupts
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 1. Google Cloud Console OAuth 2.0 Setup

1. Go to the [Google Cloud Console](https://console.cloud.google.com/).
2. Create a new project (or select an existing one).
3. Enable both APIs under **APIs & Services → Library**:
   - **Google Calendar API**
   - **Gmail API**
4. Configure the **OAuth consent screen** (**APIs & Services → OAuth consent screen**):
   - Choose **External** (or **Internal** if using Google Workspace).
   - Fill in App name, User support email, and Developer contact email.
   - Add scopes:
     - `https://www.googleapis.com/auth/calendar`
     - `https://www.googleapis.com/auth/gmail.compose`
     - `https://www.googleapis.com/auth/gmail.send`
   - While in **Testing** mode, add your own Google account under **Test users**.
5. Create OAuth credentials (**APIs & Services → Credentials → Create Credentials → OAuth client ID**):
   - Application type: **Desktop app**.
   - Name it (e.g., `Meeting Assistant Local`).
   - Click **Create**, then **Download JSON**.
6. Rename the downloaded file to `credentials.json` and place it in the project root directory (`AutomateGmail/credentials.json`).
   - On the first tool call that accesses Calendar or Gmail, a browser window will open to complete OAuth sign-in and save `token.json` locally. Subsequent calls refresh `token.json` automatically.

> Both `credentials.json` and `token.json` are listed in `.gitignore` and must never be committed.

---

## 2. Environment Setup

Create and activate a virtual environment, then install dependencies:

### Windows (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your OpenRouter API key:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:
```env
OPENROUTER_API_KEY=sk-or-v1-your-key-here
OPENROUTER_MODEL=openai/gpt-4o-mini
TIMEZONE=Asia/Kolkata
```

*(Defaults to Indian Standard Time `Asia/Kolkata`, `UTC+05:30`.)*

---

## 3. Running the Application

Open **two terminals** with `.venv` activated:

### Terminal 1 — FastAPI Backend
```powershell
uvicorn backend.api:app --reload --port 8000
```

Verify health:
```powershell
curl http://127.0.0.1:8000/health
# {"status":"ok"}
```

Interactive API docs are available at `http://127.0.0.1:8000/docs`.

### Terminal 2 — Streamlit Frontend
```powershell
streamlit run frontend/app.py
```

Open the URL shown in the terminal (default: `http://localhost:8501`).

---

## 4. API Endpoints

- `GET /health` → `{"status": "ok"}`
- `GET /threads` → Lists saved conversation threads and their status (`completed` / `waiting_for_approval`).
- `GET /threads/{thread_id}` → Returns saved messages, tool calls, and pending interrupt payloads for a thread.
- `POST /chat` → Body: `{"thread_id": "<uuid>", "message": "<text>"}`
  - Returns `{"status": "waiting_for_approval", "thread_id": "...", "interrupts": [...]}` if paused on a sensitive tool.
  - Returns `{"status": "completed", "thread_id": "...", "reply": "..."}` when finished.
- `POST /resume` → Body: `{"thread_id": "<uuid>", "decisions": [{"type": "approve"}]}`
  - Supported decision objects:
    - Approve: `{"type": "approve"}`
    - Edit & Approve: `{"type": "edit", "edited_action": {"name": "<tool>", "args": {...}}}`
    - Reject: `{"type": "reject", "message": "Optional reason"}`

---

## 5. Inspecting the SQLite Database

On Windows inside an activated `.venv`, use `python` (not `python3`):

```powershell
# List all saved threads with status and message counts
python -m scripts.inspect_db

# Inspect one thread (messages, tool calls, tool outputs, and pending HITL payload)
python -m scripts.inspect_db <thread_id>

# Optional raw JSON output
python -m scripts.inspect_db <thread_id> --json
```

---

## 6. Example Prompts to Try

- *"Fix me a 30-minute time slot with Emily to discuss her business proposal and send her a notification between 3 PM and 5 PM today."* → Checks calendar availability first, proposes concrete 30-minute open slots, asks for Emily's email if not provided, pauses for approval before `create_calendar_event`, then pauses for review/edit/approval before `send_email`.
- *"For an hour about our recent sales numbers, find me a slot between 2 PM and 5 PM today."* → Returns concrete 1-hour free slots (marked `completed` in SQLite), then pauses with `waiting_for_approval` once you pick a slot to book.
- *"Draft an email to alex@example.com about pushing our weekly sync to Friday."* → Auto-runs `draft_email`.
