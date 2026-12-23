"""Stateful LangChain / LangGraph meeting assistant agent with HITL approval."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware
from langchain.agents.middleware.types import hook_config
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver

from backend.tools import ALL_TOOLS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()

DEFAULT_MODEL = "openai/gpt-4o-mini"
DEFAULT_DB_PATH = str(PROJECT_ROOT / "checkpoints.sqlite")

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


def _extract_message_text(content: Any) -> str:
    """Extract plain text from string or multi-block message content."""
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
        return "\n".join(parts)
    return str(content)


_GENERIC_FILLER_PHRASES = {
    "meeting",
    "a meeting",
    "it is meeting",
    "it is a meeting",
    "this is a meeting",
    "this is meeting",
    "meeting discussion",
    "general meeting",
    "discussion",
    "a discussion",
    "call",
    "sync",
    "quick sync",
    "meeting invite",
    "calendar event",
    "none",
    "n/a",
    "na",
    "tbd",
    "nil",
    "no description",
    "no agenda",
    "nothing",
    "ok",
    "okay",
}

_DRAFT_FIRST_MARKER = "[INTERNAL_DRAFT_FIRST_NUDGE]"


def _is_missing_or_generic(text: str | None, min_len: int = 4) -> bool:
    """Return True if a meeting description or email body is empty or lazy filler."""
    cleaned = re.sub(r"[^a-z0-9\s/]", "", (text or "").strip().lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) < min_len:
        return True
    return cleaned in _GENERIC_FILLER_PHRASES


def _has_draft_for_email(messages: list[Any], to_email: str) -> bool:
    """Return True if draft_email already succeeded in this thread for to_email."""
    return _extract_latest_draft_id(messages, to_email) is not None


def _extract_latest_draft_id(messages: list[Any], to_email: str | None = None) -> str | None:
    """Find the most recent Gmail draft ID created in this thread (preferring matching recipient)."""
    target = (to_email or "").strip().lower()
    fallback_id: str | None = None

    for msg in reversed(messages):
        if not isinstance(msg, ToolMessage) or getattr(msg, "name", None) != "draft_email":
            continue
        raw = msg.content
        payload: dict[str, Any] | None = None
        if isinstance(raw, dict):
            payload = raw
        elif isinstance(raw, str):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    payload = parsed
            except (json.JSONDecodeError, TypeError):
                payload = None
        if not payload or payload.get("status") != "draft_created":
            continue
        draft_id = payload.get("id")
        if not draft_id:
            continue
        draft_to = str(payload.get("to") or "").strip().lower()
        if target and draft_to and target in draft_to:
            return str(draft_id)
        if fallback_id is None:
            fallback_id = str(draft_id)

    return fallback_id
def _extract_user_provided_emails(messages: list[Any]) -> set[str]:
    """Collect all lowercase email addresses explicitly typed by the user in chat."""
    emails: set[str] = set()
    for msg in messages:
        is_user_msg = isinstance(msg, HumanMessage) or (
            isinstance(msg, dict) and msg.get("role") == "user"
        )
        if not is_user_msg:
            continue
        content = msg.content if hasattr(msg, "content") else msg.get("content", "")
        for match in EMAIL_RE.findall(_extract_message_text(content)):
            emails.add(match.lower())
    return emails


class LiveClockMiddleware(AgentMiddleware):
    """Inject the exact current local date/time before every model call so it never goes stale."""

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        tz_name, now_local = get_configured_timezone()
        now_readable = now_local.strftime("%A, %B %d, %Y at %H:%M:%S %Z")
        now_iso = now_local.isoformat(timespec="seconds")
        clock_note = (
            f"LIVE CLOCK: Right now it is {now_readable} ({now_iso}, timezone={tz_name}). "
            "Use this exact current time when deciding whether any requested slot today has already passed."
        )
        base_prompt = request.system_message
        if isinstance(base_prompt, SystemMessage):
            updated_sys = SystemMessage(content=f"{base_prompt.content}\n\n{clock_note}")
        elif base_prompt is not None:
            updated_sys = SystemMessage(content=f"{getattr(base_prompt, 'content', base_prompt)}\n\n{clock_note}")
        else:
            updated_sys = SystemMessage(content=clock_note)
        return handler(request.override(system_message=updated_sys))


class RequireEmailAddressMiddleware(AgentMiddleware):
    """Ensure recipient email addresses are explicitly provided by the user before tool calls.

    Runs in ``after_model`` BEFORE ``HumanInTheLoopMiddleware`` (LangChain executes
    ``after_model`` hooks in reverse list order). Blocks unverified, guessed, empty,
    or invalid recipient emails on ``send_email``, ``draft_email``, and
    ``create_calendar_event`` and asks the user for them first.
    """

    @staticmethod
    def _is_solo_event_request(messages: list[Any]) -> bool:
        """Return True if the user explicitly asked for a personal/solo event with no attendee."""
        solo_markers = (
            "no attendee",
            "no attendees",
            "no invite",
            "no guest",
            "no guests",
            "just for me",
            "personal event",
            "personal reminder",
            "solo",
            "block my calendar",
            "without email",
            "without attendee",
            "skip attendee",
            "myself only",
        )
        for msg in messages:
            is_user_msg = isinstance(msg, HumanMessage) or (
                isinstance(msg, dict) and msg.get("role") == "user"
            )
            if not is_user_msg:
                continue
            content = msg.content if hasattr(msg, "content") else msg.get("content", "")
            text = _extract_message_text(content).lower()
            if any(marker in text for marker in solo_markers):
                return True
        return False

    @hook_config(can_jump_to=["model"])
    def after_model(self, state: dict[str, Any], runtime: Any) -> dict[str, Any] | None:
        messages = state.get("messages", [])
        if not messages:
            return None

        last_msg = messages[-1]
        if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
            return None

        guarded_tools = {"send_email", "draft_email", "create_calendar_event"}
        target_calls = [tc for tc in last_msg.tool_calls if tc.get("name") in guarded_tools]
        if not target_calls:
            return None

        user_emails = _extract_user_provided_emails(messages)
        solo_event_allowed = self._is_solo_event_request(messages)

        needs_email_for_mail = False
        needs_body_for_mail = False
        needs_email_for_event = False
        needs_purpose_for_event = False
        mail_subject = ""
        mail_body = ""
        mail_to = ""
        event_summary = ""
        event_start = ""
        event_attendee = ""

        for tc in target_calls:
            name = tc.get("name")
            args = tc.get("args") or {}

            if name in ("send_email", "draft_email"):
                raw_to = str(args.get("to") or "").strip()
                subject = str(args.get("subject") or "").strip()
                body = str(args.get("body") or "").strip()
                extracted_to = [addr.lower() for addr in EMAIL_RE.findall(raw_to)]
                if not extracted_to or not all(addr in user_emails for addr in extracted_to):
                    needs_email_for_mail = True
                    mail_subject = mail_subject or subject
                    mail_body = mail_body or body
                elif _is_missing_or_generic(body, min_len=10):
                    needs_body_for_mail = True
                    mail_to = mail_to or raw_to
                    mail_subject = mail_subject or subject

            elif name == "create_calendar_event":
                raw_attendee = str(args.get("attendee_email") or "").strip()
                summary = str(args.get("summary") or "").strip()
                start_iso = str(args.get("start_iso") or "").strip()
                description = str(args.get("description") or "").strip()
                if not raw_attendee:
                    if not solo_event_allowed:
                        needs_email_for_event = True
                        event_summary = event_summary or summary
                        event_start = event_start or start_iso
                else:
                    extracted = [addr.lower() for addr in EMAIL_RE.findall(raw_attendee)]
                    if not extracted or not all(addr in user_emails for addr in extracted):
                        needs_email_for_event = True
                        event_summary = event_summary or summary
                        event_start = event_start or start_iso
                    else:
                        event_attendee = event_attendee or raw_attendee
                if not solo_event_allowed and _is_missing_or_generic(description, min_len=3):
                    needs_purpose_for_event = True
                    event_summary = event_summary or summary
                    event_start = event_start or start_iso

        if not (
            needs_email_for_mail
            or needs_body_for_mail
            or needs_email_for_event
            or needs_purpose_for_event
        ):
            draft_calls = [tc for tc in last_msg.tool_calls if tc.get("name") == "draft_email"]
            event_calls = [tc for tc in last_msg.tool_calls if tc.get("name") == "create_calendar_event"]
            send_calls = [tc for tc in last_msg.tool_calls if tc.get("name") == "send_email"]

            # Guarantee draft_email runs alone FIRST whenever combined with event/send calls.
            if draft_calls and (event_calls or send_calls):
                return {
                    "messages": [
                        AIMessage(
                            id=last_msg.id,
                            content=last_msg.content,
                            tool_calls=draft_calls,
                        )
                    ]
                }

            # If create_calendar_event has an attendee and NO Gmail draft exists yet for them,
            # redirect the model once so the LLM drafts a tailored email BEFORE pausing on
            # "Approve & Create Event".
            already_nudged = any(
                isinstance(m, SystemMessage) and _DRAFT_FIRST_MARKER in str(m.content)
                for m in messages
            )
            if event_calls and event_attendee and not already_nudged:
                if not _has_draft_for_email(messages, event_attendee):
                    return {
                        "messages": [
                            AIMessage(id=last_msg.id, content="Preparing the email draft first."),
                            SystemMessage(
                                content=(
                                    f"{_DRAFT_FIRST_MARKER} Before calling create_calendar_event, call "
                                    f"draft_email BY ITSELF for '{event_attendee}' using the user's exact "
                                    "meeting requirement and scheduled time so a Gmail draft is ready while "
                                    "the calendar event waits for approval. After draft_email returns "
                                    "'draft_created', call create_calendar_event next."
                                )
                            ),
                        ],
                        "jump_to": "model",
                    }

            # Automatically attach the latest draft_id to send_email so Gmail deletes
            # the draft right after the approved email is sent.
            updated_calls = []
            modified = False
            for tc in last_msg.tool_calls:
                if tc.get("name") == "send_email":
                    args = dict(tc.get("args") or {})
                    if not args.get("draft_id"):
                        latest_draft_id = _extract_latest_draft_id(messages, str(args.get("to") or ""))
                        if latest_draft_id:
                            args["draft_id"] = latest_draft_id
                            tc = {**tc, "args": args}
                            modified = True
                updated_calls.append(tc)

            if modified:
                return {
                    "messages": [
                        AIMessage(
                            id=last_msg.id,
                            content=last_msg.content,
                            tool_calls=updated_calls,
                        )
                    ]
                }
            return None

        lines: list[str] = []
        if needs_email_for_mail and needs_email_for_event:
            context = f' for **"{event_summary}"**' if event_summary else ""
            lines.append(
                f"Before I schedule the event{context} or prepare/send the email for approval, "
                "please provide the **recipient's email address**."
            )
            if mail_subject:
                lines.append(f"**Planned email subject:** {mail_subject}")
            if mail_body:
                preview = mail_body if len(mail_body) <= 220 else f"{mail_body[:217]}..."
                lines.append(f"**Planned email body:**\n> {preview}")
            lines.append(
                "*(If you'd like to book the calendar event without inviting anyone, just let me know.)*"
            )
            return {"messages": [AIMessage(id=last_msg.id, content="\n\n".join(lines))]}

        if needs_email_for_event and needs_purpose_for_event:
            context = f' **"{event_summary}"**' if event_summary else ""
            when = f" ({event_start})" if event_start else ""
            return {
                "messages": [
                    AIMessage(
                        id=last_msg.id,
                        content=(
                            f"Before I draft the email and request your approval to schedule{context}{when}, "
                            "please share:\n"
                            "1. The **attendee's email address** (or let me know if this is a personal event with no attendees)\n"
                            "2. What the **meeting / email is about** (agenda, purpose, or key details to include)"
                        ),
                    )
                ]
            }

        if needs_email_for_event:
            context = f' **"{event_summary}"**' if event_summary else ""
            when = f" ({event_start})" if event_start else ""
            return {
                "messages": [
                    AIMessage(
                        id=last_msg.id,
                        content=(
                            f"Before I draft the email and request your approval to schedule{context}{when}, "
                            "please provide the **attendee's email address** (or let me know if this is "
                            "a personal event with no attendees)."
                        ),
                    )
                ]
            }

        if needs_purpose_for_event:
            context = f' **"{event_summary}"**' if event_summary else ""
            when = f" ({event_start})" if event_start else ""
            return {
                "messages": [
                    AIMessage(
                        id=last_msg.id,
                        content=(
                            f"Before I draft the email and request your approval to schedule{context}{when}, "
                            "please tell me what the **meeting is about** (agenda, purpose, or any specific "
                            "details you want included in the email and calendar description)."
                        ),
                    )
                ]
            }

        if needs_email_for_mail and needs_body_for_mail:
            return {
                "messages": [
                    AIMessage(
                        id=last_msg.id,
                        content=(
                            "Before I request your approval to send or draft this email, please provide:\n"
                            "1. The **recipient's email address**\n"
                            "2. A brief **description / details** of what you'd like the email to say"
                        ),
                    )
                ]
            }

        if needs_email_for_mail:
            subject_note = f' (subject: "{mail_subject}")' if mail_subject else ""
            body_preview = mail_body if len(mail_body) <= 220 else f"{mail_body[:217]}..."
            preview_block = f"\n\n**Planned message:**\n> {body_preview}" if body_preview else ""
            return {
                "messages": [
                    AIMessage(
                        id=last_msg.id,
                        content=(
                            f"Before I request your approval to send or draft this email{subject_note}, "
                            f"please provide the **recipient's email address**.{preview_block}"
                        ),
                    )
                ]
            }

        # needs_body_for_mail only
        subject_note = f' with subject "{mail_subject}"' if mail_subject else ""
        return {
            "messages": [
                AIMessage(
                    id=last_msg.id,
                    content=(
                        f"I have the recipient (`{mail_to}`){subject_note}. "
                        "Before I request your approval to send or draft it, please describe what you'd like "
                        "the email to say (purpose, key details, tone, or any dates/times to include)."
                    ),
                )
            ]
        }


def get_configured_timezone() -> tuple[str, datetime]:
    """Return the configured IANA timezone label and current localized datetime."""
    tz_name = os.getenv("TIMEZONE", "Asia/Kolkata").strip() or "Asia/Kolkata"
    try:
        tz = ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError):
        tz_name = "Asia/Kolkata"
        tz = ZoneInfo("Asia/Kolkata")
    return tz_name, datetime.now(tz)


def build_system_prompt() -> str:
    """Construct the agent system prompt with current localized date/time context."""
    tz_name, now_local = get_configured_timezone()
    now_iso = now_local.isoformat(timespec="seconds")
    now_readable = now_local.strftime("%A, %B %d, %Y at %H:%M:%S %Z")

    raw_offset = now_local.strftime("%z") or "+0530"
    formatted_offset = f"{raw_offset[:3]}:{raw_offset[3:]}" if len(raw_offset) == 5 else raw_offset
    tz_label = " (Indian Standard Time, UTC+05:30)" if tz_name == "Asia/Kolkata" else f" (UTC{formatted_offset})"

    sender_name = os.getenv("SENDER_NAME", "").strip()
    signoff_rule = (
        f"Sign off naturally with '{sender_name}'."
        if sender_name
        else "End with a clean sign-off like 'Best regards,' — NEVER write placeholders like '[Your Name]'."
    )

    return (
        "You are a personal assistant with access to the user's Google Calendar and Gmail. "
        "Never guess any information and always treat tool responses (such as calendar free/busy data) "
        "as the source of truth.\n\n"
        f"Current local date/time: {now_readable} ({now_iso}).\n"
        f"Default timezone: {tz_name}{tz_label}.\n"
        f"Always interpret times like '10am', '2pm to 5pm', or 'tomorrow afternoon' in {tz_name} ({formatted_offset}) — never use 'Z'/UTC unless the user explicitly asks for UTC.\n"
        "When calling check_calendar_availability and create_calendar_event, pass RFC 3339 timestamps with the explicit timezone offset "
        f"(e.g., '{formatted_offset}' for {tz_name}) and timezone='{tz_name}' unless the user asks for another timezone.\n\n"
        "Follow this exact step-by-step workflow for scheduling and email notifications:\n"
        "1. Always check calendar availability first with check_calendar_availability for the requested window. "
        "CRITICAL — NEVER propose or book time slots that are already in the past! "
        "Always check the current local time and the tool's 'status' / 'note' / 'earliest_bookable_time'. "
        "If status is 'in_the_past' (e.g., it is 10:15 PM and the user asks for 3 PM – 5 PM today), tell the user clearly that the window has already passed and offer to check tomorrow for the same window or a future time instead. "
        "If status is 'partially_in_the_past', ONLY list slots starting at or after 'earliest_bookable_time'. "
        "From the returned busy intervals, calculate and propose concrete future available slots matching the requested duration "
        "(e.g., 30-min or 1-hour increments within the window) and wait for the user to pick a slot.\n"
        "2. Before drafting or booking, make sure the user has provided ALL three items (unless it is a solo/personal event):\n"
        "   - The chosen time slot\n"
        "   - The attendee/recipient email address\n"
        "   - What the meeting/email is about — even a short 1–2 word topic (such as 'interview purpose', 'project demo', 'sales review', 'client call', or 'feedback') is enough!\n"
        "   If ANY of these is missing (or meaningless filler like 'It is meeting'), ask the user for the missing item(s) FIRST. "
        "Whenever the user gives even a 1–2 word topic, do NOT ask follow-up questions about the description — immediately expand that topic into a brief, polished, professional email body and calendar description without inventing false facts (no made-up metrics, links, or project names).\n"
        "3. Once you have all three, call draft_email BY ITSELF FIRST (wait for its 'draft_created' response) so the email tailored to the user's exact requirement is saved in Gmail Drafts right away.\n"
        "4. Next, call create_calendar_event (which pauses on 'Approve & Create Event' while the Gmail draft is already waiting in Drafts). "
        "Google Calendar does NOT auto-send an invite email when creating the event.\n"
        "5. After create_calendar_event is approved and returns the event details (and htmlLink), call send_email with the finalized tailored email (including the confirmed time and Calendar Link) and draft_id from draft_email. "
        "send_email pauses on 'Approve & Send Email' — the email is ONLY sent and the draft removed from Gmail Drafts once the user clicks approve.\n"
        "6. If a human edits or rejects a paused action, follow their feedback carefully.\n\n"
        "EMAIL WRITING QUALITY RULES:\n"
        "- Expand even brief 1–2 word user topics (e.g. 'interview purpose', 'demo', 'sales review') into a crisp, warm, natural, professional email and calendar description tailored to that exact topic — stay accurate and never fabricate facts (no fake project names, metrics, or links).\n"
        "- Never copy unrelated example topics or output lazy one-liners like 'This is for interview purpose.'\n"
        "- Use a warm, natural, crisp, professional tone — avoid robotic clichés like 'I hope this message finds you well' or 'I would like to inform you that'.\n"
        "- Keep paragraphs short and easy to scan. Include clear bulleted meeting details using '- Title:', '- Date:', '- Time:' (with IST), '- Agenda:' (from user's requirement), and '- Calendar Link: <full URL>' when available.\n"
        "- Never put literal markdown asterisks like '**Title:**' or '[Click here](url)' — use clean labels and full URLs or natural phrasing.\n"
        f"- {signoff_rule}\n"
        "- Structure template (fill strictly from the user's actual request):\n"
        "  Hi <Recipient Name>,\n\n"
        "  <1–2 clear, natural sentences based strictly on what the user asked to communicate>\n\n"
        "  Meeting Details:\n"
        "  - Title: <Meeting Title>\n"
        "  - Date: <Date>\n"
        "  - Time: <Start Time> – <End Time> IST\n"
        "  - Agenda: <User-provided purpose/agenda>\n"
        "  - Calendar Link: <Event URL once created>\n\n"
        "  <Brief closing sentence inviting any updates or questions>\n\n"
        "  Best regards,\n\n"
        "IMPORTANT for emails and calendar invites: Never invent, guess, or use placeholder email "
        "addresses (such as emily@example.com or alex@example.com) for ANY tool (send_email, draft_email, "
        "or create_calendar_event). Before calling send_email, draft_email, or create_calendar_event, "
        "always make sure the user has explicitly provided the recipient/attendee's email address in the "
        "conversation (unless the user explicitly says it is a personal event with no attendees) AND given "
        "at least a short topic/purpose for the email or meeting (1–2 words like 'interview purpose' is enough — "
        "expand it naturally into a brief, polished email and description). Only ask for clarification when "
        "the email address or topic is completely missing or generic filler (like 'It is meeting')."
    )


def build_meeting_agent(db_path: str | None = None):
    """Build and return the stateful meeting assistant graph with SQLite checkpointing."""
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your OpenRouter API key."
        )

    model_name = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    resolved_db_path = db_path or os.getenv("CHECKPOINTS_DB_PATH") or DEFAULT_DB_PATH

    Path(resolved_db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(resolved_db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    if hasattr(checkpointer, "setup"):
        checkpointer.setup()

    llm = ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        max_tokens=1500,
    )

    hitl = HumanInTheLoopMiddleware(
        interrupt_on={
            "create_calendar_event": {"allowed_decisions": ["approve", "edit", "reject"]},
            "send_email": {"allowed_decisions": ["approve", "edit", "reject"]},
        }
    )

    return create_agent(
        model=llm,
        tools=ALL_TOOLS,
        system_prompt=build_system_prompt(),
        # after_model runs in reverse order, so RequireEmailAddressMiddleware runs BEFORE hitl.
        middleware=[LiveClockMiddleware(), hitl, RequireEmailAddressMiddleware()],
        checkpointer=checkpointer,
    )
