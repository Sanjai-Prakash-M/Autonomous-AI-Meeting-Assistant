"""FastAPI server exposing /health, /chat, and /resume for the HITL meeting assistant."""

from __future__ import annotations

import logging
from threading import Lock
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langgraph.types import Command
from pydantic import BaseModel, Field

from backend.agent import PROJECT_ROOT, build_meeting_agent

load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Autonomous AI Meeting Assistant (HITL)",
    description="FastAPI backend for Google Calendar & Gmail assistant with LangGraph Human-in-the-Loop approval.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_agent: Any = None
_agent_lock = Lock()


def get_agent() -> Any:
    """Lazily instantiate the agent so /health works before OPENROUTER_API_KEY is set."""
    global _agent
    if _agent is None:
        with _agent_lock:
            if _agent is None:
                _agent = build_meeting_agent()
    return _agent


class ChatRequest(BaseModel):
    thread_id: str = Field(..., min_length=1, description="Persistent conversation thread ID.")
    message: str = Field(..., min_length=1, description="User message text.")


class ResumeRequest(BaseModel):
    thread_id: str = Field(..., min_length=1, description="Paused conversation thread ID.")
    decisions: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        description="Ordered list of HITL decisions (approve, edit, reject) matching pending actions.",
    )


def _extract_message_text(content: Any) -> str:
    """Normalize string or multi-block message content into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(p for p in parts if p)
    return str(content)


def _build_action_description(tool_name: str, args: dict[str, Any], fallback: str) -> str:
    """Create a clear, human-readable description for HITL approval cards."""
    if tool_name == "send_email":
        to_addr = str(args.get("to") or "").strip()
        subject = str(args.get("subject") or "").strip()
        body = str(args.get("body") or "").strip()
        preview = body.replace("\n", " ")
        if len(preview) > 160:
            preview = f"{preview[:157]}..."
        parts = [f"Ready to send an email to **{to_addr or 'recipient'}**"]
        if subject:
            parts.append(f"with subject **\"{subject}\"**.")
        else:
            parts[-1] += "."
        desc = " ".join(parts)
        if preview:
            desc += f"\n\nSummary: {preview}"
        return desc

    if tool_name == "create_calendar_event":
        summary = str(args.get("summary") or "Untitled event").strip()
        start_iso = str(args.get("start_iso") or "").strip()
        end_iso = str(args.get("end_iso") or "").strip()
        attendee = str(args.get("attendee_email") or "").strip()
        event_desc = str(args.get("description") or "").strip()
        msg = f"Ready to schedule **\"{summary}\"**"
        if start_iso and end_iso:
            msg += f" from `{start_iso}` to `{end_iso}`"
        if attendee:
            msg += f" with **{attendee}**"
        msg += "."
        if event_desc:
            preview = event_desc.replace("\n", " ")
            if len(preview) > 160:
                preview = f"{preview[:157]}..."
            msg += f"\n\nDescription: {preview}"
        return msg

    return fallback


def _normalize_interrupts(raw_interrupts: Any) -> list[dict[str, Any]]:
    """Normalize LangGraph/LangChain HITL interrupt payloads for API consumers."""
    items = raw_interrupts if isinstance(raw_interrupts, (list, tuple)) else [raw_interrupts]
    normalized: list[dict[str, Any]] = []

    for item in items:
        payload = item.value if hasattr(item, "value") else item
        interrupt_id = getattr(item, "id", None)

        if isinstance(payload, dict) and "action_requests" in payload:
            action_requests = payload.get("action_requests", [])
            review_configs = payload.get("review_configs", [])
            for idx, action in enumerate(action_requests):
                review_cfg = review_configs[idx] if idx < len(review_configs) else {}
                tool_name = action.get("name", "unknown_tool")
                tool_args = action.get("args", {})
                normalized.append(
                    {
                        "id": interrupt_id,
                        "name": tool_name,
                        "args": tool_args,
                        "description": _build_action_description(
                            tool_name, tool_args, action.get("description", "")
                        ),
                        "allowed_decisions": review_cfg.get(
                            "allowed_decisions", ["approve", "edit", "reject"]
                        ),
                    }
                )
        elif isinstance(payload, dict):
            tool_name = payload.get("name") or payload.get("tool") or "action"
            tool_args = payload.get("args") or payload.get("arguments") or payload
            normalized.append(
                {
                    "id": interrupt_id,
                    "name": tool_name,
                    "args": tool_args,
                    "description": _build_action_description(
                        tool_name, tool_args, payload.get("description", "")
                    ),
                    "allowed_decisions": payload.get(
                        "allowed_decisions", ["approve", "edit", "reject"]
                    ),
                }
            )
        else:
            normalized.append(
                {
                    "id": interrupt_id,
                    "name": "action",
                    "args": {"value": str(payload)},
                    "description": "",
                    "allowed_decisions": ["approve", "edit", "reject"],
                }
            )

    return normalized


def _format_result(thread_id: str, state_output: dict[str, Any]) -> dict[str, Any]:
    """Convert raw LangGraph invoke output into the normalized API response format."""
    if state_output.get("__interrupt__"):
        interrupts = _normalize_interrupts(state_output["__interrupt__"])
        messages = state_output.get("messages", [])
        from backend.agent import _extract_latest_draft_id

        for item in interrupts:
            if item.get("name") == "create_calendar_event":
                attendee = str(item.get("args", {}).get("attendee_email") or "").strip()
                if attendee and _extract_latest_draft_id(messages, attendee):
                    item["description"] = (
                        item.get("description", "")
                        + f"\n\n**Gmail draft ready:** A draft email for **{attendee}** is already saved in Gmail Drafts. "
                        "After approving & creating this event, you'll review and click **Approve & Send Email** before anything is sent."
                    )
        return {
            "status": "waiting_for_approval",
            "thread_id": thread_id,
            "interrupts": interrupts,
        }

    messages = state_output.get("messages", [])
    reply = ""
    if messages:
        last_msg = messages[-1]
        content = last_msg.content if hasattr(last_msg, "content") else last_msg.get("content", "")
        reply = _extract_message_text(content)

    return {
        "status": "completed",
        "thread_id": thread_id,
        "reply": reply,
    }


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/threads")
def list_saved_threads() -> dict[str, Any]:
    """List saved conversation threads and their current status from SQLite."""
    from scripts.inspect_db import list_threads

    db_path = PROJECT_ROOT / "checkpoints.sqlite"
    return {"threads": list_threads(db_path)}


@app.get("/threads/{thread_id}")
def get_saved_thread(thread_id: str) -> dict[str, Any]:
    """Inspect a saved thread's messages, tool calls, and HITL interrupt payload."""
    from scripts.inspect_db import inspect_thread

    db_path = PROJECT_ROOT / "checkpoints.sqlite"
    data = inspect_thread(db_path, thread_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")
    return data


@app.post("/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    """Send a user message for a conversation thread and return response or HITL interrupt."""
    try:
        agent = get_agent()
        config = {"configurable": {"thread_id": req.thread_id}}
        result = agent.invoke(
            {"messages": [{"role": "user", "content": req.message}]},
            config=config,
        )
        return _format_result(req.thread_id, result)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Error processing /chat for thread_id=%s", req.thread_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/resume")
def resume(req: ResumeRequest) -> dict[str, Any]:
    """Resume a paused HITL conversation thread with human approval decisions."""
    try:
        agent = get_agent()
        config = {"configurable": {"thread_id": req.thread_id}}
        result = agent.invoke(
            Command(resume={"decisions": req.decisions}),
            config=config,
        )
        return _format_result(req.thread_id, result)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Error processing /resume for thread_id=%s", req.thread_id)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
