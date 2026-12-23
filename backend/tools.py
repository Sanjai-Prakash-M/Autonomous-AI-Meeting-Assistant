"""Google OAuth 2.0 helper and Calendar / Gmail LangChain tools."""

from __future__ import annotations

import base64
import html
import os
import re
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from langchain_core.tools import tool

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")

SCOPES = [
    "https://www.googleapis.com/auth/calendar",
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/gmail.send",
]


def _resolve_path(path_value: str | None, env_var: str, default_filename: str) -> Path:
    """Resolve credential/token file paths from explicit arg, env var, CWD, or project root."""
    raw = path_value or os.getenv(env_var) or default_filename
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    return (PROJECT_ROOT / candidate).resolve()


def get_google_creds(
    credentials_path: str | None = None,
    token_path: str | None = None,
) -> Credentials:
    """Load, refresh, or interactively create Google OAuth 2.0 user credentials.

    Uses ``credentials.json`` (Desktop App OAuth client) and persists the
    authorized user token to ``token.json`` so future calls refresh silently.
    """
    creds_file = _resolve_path(credentials_path, "GOOGLE_CREDENTIALS_PATH", "credentials.json")
    token_file = _resolve_path(token_path, "GOOGLE_TOKEN_PATH", "token.json")

    creds: Credentials | None = None
    if token_file.exists():
        creds = Credentials.from_authorized_user_file(str(token_file), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not creds_file.exists():
                raise FileNotFoundError(
                    f"Google OAuth credentials file not found at '{creds_file}'. "
                    "Download your Desktop App OAuth client JSON from Google Cloud Console "
                    "and save it as 'credentials.json' in the project root (see README.md)."
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(creds_file), SCOPES)
            creds = flow.run_local_server(port=0)

        token_file.parent.mkdir(parents=True, exist_ok=True)
        token_file.write_text(creds.to_json(), encoding="utf-8")

    return creds


def _validate_email_address(value: str | None) -> str | None:
    """Validate that a recipient/attendee string contains a valid email address."""
    cleaned = (value or "").strip()
    if not cleaned:
        return None
    matches = EMAIL_RE.findall(cleaned)
    return cleaned if matches else None


_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
_MD_BOLD_RE = re.compile(r"\*\*([^*\n]+)\*\*")
_PLACEHOLDER_NAME_RE = re.compile(r"^\s*\[Your Name\]\s*$", re.IGNORECASE | re.MULTILINE)


def _clean_plain_email_body(body: str) -> str:
    """Clean stray markdown/placeholders so plain-text emails read naturally."""
    sender_name = os.getenv("SENDER_NAME", "").strip()
    if sender_name:
        cleaned = _PLACEHOLDER_NAME_RE.sub(sender_name, body)
    else:
        cleaned = _PLACEHOLDER_NAME_RE.sub("", body)

    # Convert [label](url) -> label: url so no literal markdown brackets leak
    cleaned = _MD_LINK_RE.sub(r"\1: \2", cleaned)
    # Strip **bold** markers in plain text
    cleaned = _MD_BOLD_RE.sub(r"\1", cleaned)
    # Collapse 3+ consecutive blank lines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _format_inline_html(text: str) -> str:
    """Escape text and safely render inline bold and links for HTML email output."""
    escaped = html.escape(text)
    # Restore markdown links as clean anchor tags
    escaped = re.sub(
        r"\[([^\]]+)\]\((https?://[^\s)]+)\)",
        lambda m: (
            f'<a href="{html.escape(m.group(2), quote=True)}" '
            'style="color:#1a73e8;text-decoration:none;font-weight:500;">'
            f"{m.group(1)}</a>"
        ),
        escaped,
    )
    # Restore **bold**
    escaped = re.sub(r"\*\*([^*\n]+)\*\*", r"<strong>\1</strong>", escaped)
    # Auto-link bare URLs not already inside href="..."
    escaped = re.sub(
        r'(?<!href=")(?<!">)(https?://[^\s<]+)',
        lambda m: (
            f'<a href="{html.escape(m.group(1), quote=True)}" '
            'style="color:#1a73e8;text-decoration:none;">'
            f"{m.group(1)}</a>"
        ),
        escaped,
    )
    return escaped


def _render_email_html(raw_body: str) -> str:
    """Render a clean, professional HTML email body from structured text."""
    sender_name = os.getenv("SENDER_NAME", "").strip()
    body = _PLACEHOLDER_NAME_RE.sub(sender_name, raw_body) if sender_name else _PLACEHOLDER_NAME_RE.sub("", raw_body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()

    lines = body.splitlines()
    blocks: list[str] = []
    list_items: list[str] = []

    def _flush_list() -> None:
        if not list_items:
            return
        rows = "".join(
            f'<li style="margin:6px 0;color:#202124;">{item}</li>' for item in list_items
        )
        blocks.append(
            '<div style="background:#f8f9fa;border:1px solid #e0e0e0;border-radius:8px;'
            'padding:12px 18px;margin:12px 0;">'
            f'<ul style="margin:0;padding-left:18px;list-style-type:disc;">{rows}</ul></div>'
        )
        list_items.clear()

    paragraph_lines: list[str] = []

    def _flush_paragraph() -> None:
        if not paragraph_lines:
            return
        joined = "<br>".join(_format_inline_html(ln) for ln in paragraph_lines)
        blocks.append(f'<p style="margin:0 0 14px 0;color:#202124;">{joined}</p>')
        paragraph_lines.clear()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            _flush_list()
            _flush_paragraph()
            continue

        if stripped.startswith(("- ", "• ", "* ")):
            _flush_paragraph()
            list_items.append(_format_inline_html(stripped[2:].strip()))
        else:
            _flush_list()
            paragraph_lines.append(stripped)

    _flush_list()
    _flush_paragraph()

    inner_html = "\n".join(blocks)
    return (
        "<!DOCTYPE html>"
        '<html><body style="margin:0;padding:16px;background:#ffffff;'
        "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Arial,sans-serif;"
        'font-size:15px;line-height:1.6;color:#202124;">'
        '<div style="max-width:600px;margin:0 auto;">'
        f"{inner_html}"
        "</div></body></html>"
    )


def _build_encoded_message(to: str, subject: str, body: str) -> str:
    """Create a base64url-encoded multipart (plain text + clean HTML) email payload."""
    plain_body = _clean_plain_email_body(body)
    html_body = _render_email_html(body)

    msg = EmailMessage()
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(plain_body)
    msg.add_alternative(html_body, subtype="html")
    return base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8")


def _get_tz(tz_name: str | None = None) -> tuple[str, ZoneInfo]:
    """Return validated IANA timezone name and ZoneInfo (defaults to Asia/Kolkata)."""
    name = (tz_name or os.getenv("TIMEZONE", "Asia/Kolkata") or "Asia/Kolkata").strip()
    try:
        return name, ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return "Asia/Kolkata", ZoneInfo("Asia/Kolkata")


def _parse_iso_aware(value: str, fallback_tz: ZoneInfo) -> datetime | None:
    """Parse an ISO 8601 / RFC 3339 timestamp into a timezone-aware datetime."""
    cleaned = (value or "").strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = f"{cleaned[:-1]}+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=fallback_tz)
    return dt.astimezone(fallback_tz)


def _round_up_to_5min(dt: datetime) -> datetime:
    """Round a datetime up to the next 5-minute boundary."""
    discard = timedelta(
        minutes=dt.minute % 5,
        seconds=dt.second,
        microseconds=dt.microsecond,
    )
    if discard == timedelta(0):
        return dt
    return dt - discard + timedelta(minutes=5)


@tool
def check_calendar_availability(
    time_min: str,
    time_max: str,
    timezone: str = "Asia/Kolkata",
) -> dict:
    """Check busy intervals on the user's primary Google Calendar using the FreeBusy API.

    Also compares the requested window against the current local date/time so past
    windows are clearly flagged as unavailable for booking.

    Args:
        time_min: Start of the query window as an RFC 3339 / ISO 8601 timestamp
            (e.g. "2026-12-23T09:00:00+05:30").
        time_max: End of the query window as an RFC 3339 / ISO 8601 timestamp.
        timezone: IANA timezone name for interpreting/returning times (default "Asia/Kolkata").

    Returns:
        A dict containing status, current_time, earliest_bookable_time, busy intervals,
        note (when past or partially past), and any API errors.
    """
    tz_name, tz = _get_tz(timezone)
    now = datetime.now(tz)
    start_dt = _parse_iso_aware(time_min, tz)
    end_dt = _parse_iso_aware(time_max, tz)

    if start_dt and end_dt and end_dt <= now:
        return {
            "calendar": "primary",
            "status": "in_the_past",
            "available_for_booking": False,
            "timezone": tz_name,
            "current_time": now.isoformat(timespec="seconds"),
            "time_min": time_min,
            "time_max": time_max,
            "busy": [],
            "errors": [],
            "note": (
                f"The requested time window ({start_dt.strftime('%Y-%m-%d %I:%M %p')} to "
                f"{end_dt.strftime('%I:%M %p')} {tz_name}) has already passed. "
                f"Current local time is {now.strftime('%Y-%m-%d %I:%M %p %Z')}. "
                "Do NOT propose these past slots. Inform the user clearly and offer to check "
                "tomorrow for the same window or a later future time."
            ),
        }

    creds = get_google_creds()
    service = build("calendar", "v3", credentials=creds)
    body = {
        "timeMin": time_min,
        "timeMax": time_max,
        "timeZone": tz_name,
        "items": [{"id": "primary"}],
    }
    result = service.freebusy().query(body=body).execute()
    primary = result.get("calendars", {}).get("primary", {})

    response: dict = {
        "calendar": "primary",
        "status": "ok",
        "available_for_booking": True,
        "timezone": tz_name,
        "current_time": now.isoformat(timespec="seconds"),
        "time_min": time_min,
        "time_max": time_max,
        "busy": primary.get("busy", []),
        "errors": primary.get("errors", []),
    }
    if start_dt and end_dt and start_dt < now < end_dt:
        earliest = _round_up_to_5min(now)
        response["status"] = "partially_in_the_past"
        response["earliest_bookable_time"] = earliest.isoformat(timespec="seconds")
        response["note"] = (
            f"Part of this window has already passed (current local time: "
            f"{now.strftime('%Y-%m-%d %I:%M %p %Z')}). "
            f"ONLY propose slots starting at or after {earliest.strftime('%I:%M %p')} {tz_name}."
        )
    return response


@tool
def create_calendar_event(
    summary: str,
    start_iso: str,
    end_iso: str,
    attendee_email: str | None = None,
    description: str = "",
) -> dict:
    """Create an event on the user's primary Google Calendar.

    By default, ``sendUpdates`` uses ``CALENDAR_SEND_UPDATES`` (default ``"none"``)
    so Google Calendar does NOT auto-email an unapproved invite from the sender's
    calendar. The receiver is notified only via the drafted and human-approved email.
    Set ``CALENDAR_SEND_UPDATES=all`` in ``.env`` if you also want Google's native
    calendar invite email sent automatically.

    Args:
        summary: Title/subject of the calendar event.
        start_iso: Start date-time in RFC 3339 / ISO 8601 format with timezone offset.
        end_iso: End date-time in RFC 3339 / ISO 8601 format with timezone offset.
        attendee_email: Optional guest email address to record on the event.
        description: Optional event description or agenda.

    Returns:
        A dict with event id, htmlLink, status, summary, start, end, attendees, and sendUpdates.
    """
    tz_name, tz = _get_tz()
    now = datetime.now(tz)
    start_dt = _parse_iso_aware(start_iso, tz)
    end_dt = _parse_iso_aware(end_iso, tz)
    if start_dt and start_dt < now:
        return {
            "status": "error",
            "error": (
                f"Cannot schedule an event in the past ({start_dt.strftime('%Y-%m-%d %I:%M %p %Z')}). "
                f"Current local time is {now.strftime('%Y-%m-%d %I:%M %p %Z')}. "
                "Ask the user to choose a future time slot."
            ),
        }
    if start_dt and end_dt and end_dt <= start_dt:
        return {
            "status": "error",
            "error": "Event end_iso must be later than start_iso.",
        }

    send_updates = os.getenv("CALENDAR_SEND_UPDATES", "none").strip()
    if send_updates not in ("none", "externalOnly", "all"):
        send_updates = "none"
    event: dict = {
        "summary": summary,
        "description": description,
        "start": {"dateTime": start_iso, "timeZone": tz_name},
        "end": {"dateTime": end_iso, "timeZone": tz_name},
    }
    if attendee_email:
        validated_attendee = _validate_email_address(attendee_email)
        if not validated_attendee:
            return {
                "status": "error",
                "error": (
                    f"Invalid attendee email address: '{attendee_email}'. "
                    "Please ask the user for a valid attendee email address."
                ),
            }
        event["attendees"] = [{"email": validated_attendee}]

    creds = get_google_creds()
    service = build("calendar", "v3", credentials=creds)

    created = (
        service.events()
        .insert(calendarId="primary", body=event, sendUpdates=send_updates)
        .execute()
    )
    return {
        "id": created.get("id"),
        "htmlLink": created.get("htmlLink"),
        "status": "created",
        "summary": created.get("summary", summary),
        "start": created.get("start"),
        "end": created.get("end"),
        "attendees": created.get("attendees", []),
        "sendUpdates": send_updates,
    }


@tool
def draft_email(to: str, subject: str, body: str) -> dict:
    """Create a Gmail draft without sending it.

    Args:
        to: Recipient email address.
        subject: Clear, specific email subject line matching the user's purpose.
        body: Complete, well-written plain-text email body tailored to the user's
            need (appropriate greeting, clear purpose/description, relevant details
            such as dates/times/agenda if applicable, and a polite sign-off).

    Returns:
        A dict with draft id, underlying message_id, status, recipient, and subject.
    """
    validated_to = _validate_email_address(to)
    if not validated_to:
        return {
            "status": "error",
            "error": (
                "Recipient email address ('to') is missing or invalid. "
                "Do not guess an email address — ask the user for the recipient's email address."
            ),
        }
    creds = get_google_creds()
    service = build("gmail", "v1", credentials=creds)
    raw = _build_encoded_message(to=validated_to, subject=subject, body=body)
    draft = (
        service.users()
        .drafts()
        .create(userId="me", body={"message": {"raw": raw}})
        .execute()
    )
    return {
        "id": draft.get("id"),
        "message_id": draft.get("message", {}).get("id"),
        "status": "draft_created",
        "to": validated_to,
        "subject": subject,
    }


@tool
def send_email(
    to: str,
    subject: str,
    body: str,
    draft_id: str | None = None,
) -> dict:
    """Send an email via the Gmail API and remove its corresponding draft if present.

    Args:
        to: Recipient email address (must be explicitly provided by the user).
        subject: Clear, specific email subject line matching the user's purpose.
        body: Polished, natural email body tailored to the user's need (greeting,
            concise purpose, structured meeting details if applicable, and clean sign-off
            with no placeholders like [Your Name]).
        draft_id: Optional Gmail draft ID to delete automatically after sending.

    Returns:
        A dict with message id, threadId, status, recipient, subject, draft_id, and draft_deleted.
    """
    validated_to = _validate_email_address(to)
    if not validated_to:
        return {
            "status": "error",
            "error": (
                "Recipient email address ('to') is missing or invalid. "
                "Do not guess an email address — ask the user for the recipient's email address."
            ),
        }
    creds = get_google_creds()
    service = build("gmail", "v1", credentials=creds)
    raw = _build_encoded_message(to=validated_to, subject=subject, body=body)
    sent = service.users().messages().send(userId="me", body={"raw": raw}).execute()

    draft_deleted = False
    if draft_id:
        try:
            service.users().drafts().delete(userId="me", id=draft_id).execute()
            draft_deleted = True
        except HttpError as exc:
            # Draft may already have been deleted manually; never fail the sent email result.
            if getattr(exc.resp, "status", None) != 404:
                raise

    return {
        "id": sent.get("id"),
        "threadId": sent.get("threadId"),
        "status": "sent",
        "to": validated_to,
        "subject": subject,
        "draft_id": draft_id,
        "draft_deleted": draft_deleted,
    }


ALL_TOOLS = [
    check_calendar_availability,
    create_calendar_event,
    draft_email,
    send_email,
]
