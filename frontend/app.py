"""Streamlit chat UI with thread_id persistence and HITL approval cards."""

from __future__ import annotations

import json
import os
import uuid
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

DEFAULT_BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

TOOL_LABELS = {
    "create_calendar_event": "Create Google Calendar Event",
    "send_email": "Send Email via Gmail",
}


def _load_thread_from_backend(base_url: str, thread_id: str) -> None:
    """Restore visible chat messages and any pending interrupt for a URL thread_id."""
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/threads/{thread_id}", timeout=5)
        if resp.status_code != 200:
            return
        data = resp.json()
    except requests.RequestException:
        return

    restored_messages: list[dict[str, str]] = []
    for msg in data.get("messages", []):
        msg_type = msg.get("type")
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if msg_type == "HumanMessage":
            restored_messages.append({"role": "user", "content": content})
        elif msg_type == "AIMessage" and content != "Preparing the email draft first.":
            restored_messages.append({"role": "assistant", "content": content})

    st.session_state.messages = restored_messages
    if data.get("status") == "waiting_for_approval":
        st.session_state.pending_interrupts = data.get("interrupts", [])
    else:
        st.session_state.pending_interrupts = []


def init_session_state() -> None:
    """Initialize persistent Streamlit session state keys synced with URL thread_id."""
    if "backend_url" not in st.session_state:
        st.session_state.backend_url = DEFAULT_BACKEND_URL

    url_thread_id = str(st.query_params.get("thread_id", "")).strip()
    if "thread_id" not in st.session_state:
        if url_thread_id:
            st.session_state.thread_id = url_thread_id
            st.session_state.messages = []
            st.session_state.pending_interrupts = []
            _load_thread_from_backend(st.session_state.backend_url, url_thread_id)
        else:
            st.session_state.thread_id = str(uuid.uuid4())
            st.query_params["thread_id"] = st.session_state.thread_id
            st.session_state.messages = []
            st.session_state.pending_interrupts = []
    elif url_thread_id != st.session_state.thread_id:
        if url_thread_id:
            st.session_state.thread_id = url_thread_id
            _clear_hitl_edit_state()
            _load_thread_from_backend(st.session_state.backend_url, url_thread_id)
        else:
            st.query_params["thread_id"] = st.session_state.thread_id

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_interrupts" not in st.session_state:
        st.session_state.pending_interrupts = []
    if "hitl_edit_mode" not in st.session_state:
        st.session_state.hitl_edit_mode = {}
    if "hitl_edited_args" not in st.session_state:
        st.session_state.hitl_edited_args = {}


def _clear_hitl_edit_state() -> None:
    """Reset any local draft edits on HITL approval cards."""
    st.session_state.hitl_edit_mode = {}
    st.session_state.hitl_edited_args = {}


def start_new_conversation() -> None:
    """Reset chat history, generate a fresh thread_id, and update the URL."""
    new_thread_id = str(uuid.uuid4())
    st.session_state.thread_id = new_thread_id
    st.query_params["thread_id"] = new_thread_id
    st.session_state.messages = []
    st.session_state.pending_interrupts = []
    _clear_hitl_edit_state()


def handle_backend_response(data: dict[str, Any]) -> None:
    """Update messages and pending_interrupts based on normalized API response."""
    status = data.get("status")
    _clear_hitl_edit_state()
    if status == "waiting_for_approval":
        st.session_state.pending_interrupts = data.get("interrupts", [])
    elif status == "completed":
        st.session_state.pending_interrupts = []
        reply = data.get("reply", "").strip() or "(Completed with no text reply.)"
        st.session_state.messages.append({"role": "assistant", "content": reply})
    else:
        st.session_state.pending_interrupts = []
        st.error(f"Unexpected backend response status: {status}")


def post_json(url: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    """Send a POST JSON request and display user-friendly errors on failure."""
    try:
        resp = requests.post(url, json=payload, timeout=120)
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            st.error(f"Backend error ({resp.status_code}): {detail}")
            return None
        return resp.json()
    except requests.RequestException as exc:
        st.error(f"Failed to reach backend at {url}: {exc}")
        return None


def render_editable_args(
    tool_name: str,
    args: dict[str, Any],
    key_prefix: str,
) -> tuple[dict[str, Any], str | None]:
    """Render form fields for tool arguments with an optional raw JSON toggle."""
    use_raw_json = st.toggle("Edit raw JSON", value=False, key=f"{key_prefix}_raw_toggle")

    if use_raw_json:
        raw_text = st.text_area(
            "Arguments (JSON)",
            value=json.dumps(args, indent=2),
            height=220,
            key=f"{key_prefix}_raw_json",
        )
        try:
            parsed = json.loads(raw_text)
            if not isinstance(parsed, dict):
                return args, "JSON must be an object (dictionary)."
            return parsed, None
        except json.JSONDecodeError as exc:
            return args, f"Invalid JSON: {exc}"

    edited: dict[str, Any] = dict(args)
    if tool_name == "create_calendar_event":
        edited["summary"] = st.text_input(
            "Event Summary",
            value=str(args.get("summary", "")),
            key=f"{key_prefix}_summary",
        )
        col1, col2 = st.columns(2)
        with col1:
            edited["start_iso"] = st.text_input(
                "Start (ISO 8601)",
                value=str(args.get("start_iso", "")),
                key=f"{key_prefix}_start_iso",
            )
        with col2:
            edited["end_iso"] = st.text_input(
                "End (ISO 8601)",
                value=str(args.get("end_iso", "")),
                key=f"{key_prefix}_end_iso",
            )
        attendee_val = args.get("attendee_email")
        attendee_input = st.text_input(
            "Attendee Email (optional)",
            value="" if attendee_val is None else str(attendee_val),
            key=f"{key_prefix}_attendee_email",
        )
        edited["attendee_email"] = attendee_input.strip() or None
        edited["description"] = st.text_area(
            "Description",
            value=str(args.get("description", "")),
            height=100,
            key=f"{key_prefix}_description",
        )
    elif tool_name == "send_email":
        edited["to"] = st.text_input(
            "To",
            value=str(args.get("to", "")),
            key=f"{key_prefix}_to",
        )
        edited["subject"] = st.text_input(
            "Subject",
            value=str(args.get("subject", "")),
            key=f"{key_prefix}_subject",
        )
        edited["body"] = st.text_area(
            "Body",
            value=str(args.get("body", "")),
            height=220,
            key=f"{key_prefix}_body",
        )
        if args.get("draft_id"):
            edited["draft_id"] = args["draft_id"]
    else:
        for field_name, field_value in args.items():
            if isinstance(field_value, str) and ("\n" in field_value or len(field_value) > 80):
                edited[field_name] = st.text_area(
                    field_name,
                    value=field_value,
                    key=f"{key_prefix}_{field_name}",
                )
            elif isinstance(field_value, bool):
                edited[field_name] = st.checkbox(
                    field_name,
                    value=field_value,
                    key=f"{key_prefix}_{field_name}",
                )
            elif field_value is None or isinstance(field_value, (str, int, float)):
                edited[field_name] = st.text_input(
                    field_name,
                    value="" if field_value is None else str(field_value),
                    key=f"{key_prefix}_{field_name}",
                )
            else:
                raw_field = st.text_area(
                    f"{field_name} (JSON)",
                    value=json.dumps(field_value, indent=2),
                    key=f"{key_prefix}_{field_name}",
                )
                try:
                    edited[field_name] = json.loads(raw_field)
                except json.JSONDecodeError as exc:
                    return edited, f"Invalid JSON for '{field_name}': {exc}"

    return edited, None


def submit_decisions(backend_url: str, decisions: list[dict[str, Any]]) -> None:
    """POST human approval decisions to /resume and refresh the UI."""
    with st.spinner("Resuming agent with your decision..."):
        data = post_json(
            f"{backend_url.rstrip('/')}/resume",
            {"thread_id": st.session_state.thread_id, "decisions": decisions},
        )
    if data is not None:
        handle_backend_response(data)
        st.rerun()


def _render_readonly_preview(tool_name: str, args: dict[str, Any]) -> None:
    """Display a clean read-only preview of a pending action's arguments."""
    if tool_name == "send_email":
        st.markdown(f"**To:** `{args.get('to', '')}`")
        st.markdown(f"**Subject:** {args.get('subject', '')}")
        st.markdown("**Body:**")
        st.text(str(args.get("body", "")))
    elif tool_name == "create_calendar_event":
        st.markdown(f"**Summary:** {args.get('summary', '')}")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**Start:** `{args.get('start_iso', '')}`")
        with col2:
            st.markdown(f"**End:** `{args.get('end_iso', '')}`")
        st.markdown(f"**Attendee Email:** `{args.get('attendee_email') or 'None'}`")
        if args.get("description"):
            st.markdown(f"**Description:** {args.get('description', '')}")
    else:
        st.json(args)


def render_approval_cards(backend_url: str) -> None:
    """Render HITL review cards with a safe 2-step Edit -> Save Preview -> Confirm flow.

    Clicking 'Edit' or pressing Enter in any input field NEVER sends or executes
    the action. Only clicking 'Approve & Execute' / 'Confirm & ...' / 'Reject'
    posts to /resume.
    """
    interrupts = st.session_state.pending_interrupts
    if not interrupts:
        return

    st.warning("Human-in-the-Loop approval is required before the assistant executes these actions.")

    if len(interrupts) == 1:
        item = interrupts[0]
        tool_name = item.get("name", "unknown_tool")
        original_args = item.get("args", {})
        label = TOOL_LABELS.get(tool_name, tool_name)
        card_id = f"{st.session_state.thread_id}_{len(st.session_state.messages)}_0"
        key_prefix = f"hitl_{card_id}"

        in_edit_mode = st.session_state.hitl_edit_mode.get(card_id, False)
        current_args = st.session_state.hitl_edited_args.get(card_id, original_args)
        has_saved_edits = card_id in st.session_state.hitl_edited_args
        confirm_label = "Confirm & Send Email" if tool_name == "send_email" else (
            "Confirm & Create Event" if tool_name == "create_calendar_event" else "Confirm & Execute"
        )
        approve_label = "Approve & Send Email" if tool_name == "send_email" else (
            "Approve & Create Event" if tool_name == "create_calendar_event" else "Approve & Execute"
        )

        with st.container(border=True):
            st.subheader(f"Approval Required: {label}")
            st.caption(f"Tool: `{tool_name}`")
            if item.get("description") and not has_saved_edits:
                st.info(item["description"])
            elif has_saved_edits:
                st.success("Showing your saved edits below. Click **Confirm** to execute, or **Edit** to adjust again.")

            with st.expander("View raw interrupt payload (JSON)", expanded=False):
                st.json(item)

            if in_edit_mode:
                st.caption("Edit the fields below. Pressing **Enter** will NOT send or execute anything.")
                edited_args, json_error = render_editable_args(tool_name, current_args, key_prefix)
                if json_error:
                    st.error(json_error)

                col_save, col_cancel = st.columns(2)
                with col_save:
                    if st.button(
                        "Save Preview (Does Not Send)",
                        type="primary",
                        use_container_width=True,
                        disabled=json_error is not None,
                        key=f"{key_prefix}_save_preview",
                    ):
                        st.session_state.hitl_edited_args[card_id] = edited_args
                        st.session_state.hitl_edit_mode[card_id] = False
                        st.rerun()
                with col_cancel:
                    if st.button("Cancel Edit", use_container_width=True, key=f"{key_prefix}_cancel_edit"):
                        st.session_state.hitl_edit_mode[card_id] = False
                        st.rerun()
                return

            _render_readonly_preview(tool_name, current_args)

            reject_reason = st.text_input(
                "Optional rejection reason (used only if you click Reject)",
                placeholder="e.g., Let's schedule this for tomorrow afternoon instead.",
                key=f"{key_prefix}_reject_reason",
            )

            col_approve, col_edit, col_reject = st.columns(3)
            with col_approve:
                if st.button(
                    confirm_label if has_saved_edits else approve_label,
                    type="primary",
                    use_container_width=True,
                    key=f"{key_prefix}_approve",
                ):
                    if has_saved_edits:
                        submit_decisions(
                            backend_url,
                            [
                                {
                                    "type": "edit",
                                    "edited_action": {"name": tool_name, "args": current_args},
                                }
                            ],
                        )
                    else:
                        submit_decisions(backend_url, [{"type": "approve"}])
            with col_edit:
                if st.button("Edit", use_container_width=True, key=f"{key_prefix}_open_edit"):
                    st.session_state.hitl_edit_mode[card_id] = True
                    st.rerun()
            with col_reject:
                if st.button("Reject", use_container_width=True, key=f"{key_prefix}_reject"):
                    decision: dict[str, Any] = {"type": "reject"}
                    if reject_reason.strip():
                        decision["message"] = reject_reason.strip()
                    submit_decisions(backend_url, [decision])
        return

    # Multiple actions paused in a single interrupt
    decisions: list[dict[str, Any]] = []
    any_editing = False
    for idx, item in enumerate(interrupts):
        tool_name = item.get("name", "unknown_tool")
        original_args = item.get("args", {})
        label = TOOL_LABELS.get(tool_name, tool_name)
        card_id = f"{st.session_state.thread_id}_{len(st.session_state.messages)}_{idx}"
        key_prefix = f"hitl_{card_id}"
        in_edit_mode = st.session_state.hitl_edit_mode.get(card_id, False)
        current_args = st.session_state.hitl_edited_args.get(card_id, original_args)
        has_saved_edits = card_id in st.session_state.hitl_edited_args

        with st.container(border=True):
            st.subheader(f"Action {idx + 1}: {label}")
            st.caption(f"Tool: `{tool_name}`")
            if item.get("description") and not has_saved_edits:
                st.info(item["description"])
            elif has_saved_edits:
                st.success("Saved edits applied to preview.")

            if in_edit_mode:
                any_editing = True
                st.caption("Edit the fields below. Pressing **Enter** will NOT send or execute anything.")
                edited_args, json_error = render_editable_args(tool_name, current_args, key_prefix)
                if json_error:
                    st.error(json_error)
                col_save, col_cancel = st.columns(2)
                with col_save:
                    if st.button(
                        "Save Preview",
                        type="primary",
                        disabled=json_error is not None,
                        key=f"{key_prefix}_save_preview",
                    ):
                        st.session_state.hitl_edited_args[card_id] = edited_args
                        st.session_state.hitl_edit_mode[card_id] = False
                        st.rerun()
                with col_cancel:
                    if st.button("Cancel Edit", key=f"{key_prefix}_cancel_edit"):
                        st.session_state.hitl_edit_mode[card_id] = False
                        st.rerun()
                continue

            _render_readonly_preview(tool_name, current_args)
            col_choice, col_edit_btn = st.columns([3, 1])
            with col_choice:
                choice = st.radio(
                    "Decision",
                    options=["Approve", "Reject"],
                    horizontal=True,
                    key=f"{key_prefix}_choice",
                )
            with col_edit_btn:
                if st.button("Edit", key=f"{key_prefix}_open_edit", use_container_width=True):
                    st.session_state.hitl_edit_mode[card_id] = True
                    st.rerun()

            reject_reason = ""
            if choice == "Reject":
                reject_reason = st.text_input(
                    "Optional rejection reason",
                    key=f"{key_prefix}_reject_reason",
                )

            if choice == "Approve":
                if has_saved_edits:
                    decisions.append(
                        {
                            "type": "edit",
                            "edited_action": {"name": tool_name, "args": current_args},
                        }
                    )
                else:
                    decisions.append({"type": "approve"})
            else:
                decision = {"type": "reject"}
                if reject_reason.strip():
                    decision["message"] = reject_reason.strip()
                decisions.append(decision)

    if st.button(
        "Submit All Decisions",
        type="primary",
        disabled=any_editing,
    ):
        submit_decisions(backend_url, decisions)


def main() -> None:
    st.set_page_config(
        page_title="AI Meeting Assistant (HITL)",
        page_icon="📅",
        layout="wide",
    )
    init_session_state()

    with st.sidebar:
        st.title("Meeting Assistant")
        st.caption("Google Calendar & Gmail with Human-in-the-Loop approval.")

        if st.button("New Conversation", type="primary", use_container_width=True):
            start_new_conversation()
            st.rerun()

        st.divider()
        st.markdown("**Tool Approval Policy**")
        st.markdown(
            "- `check_calendar_availability` — Auto-runs\n"
            "- `draft_email` — Auto-runs\n"
            "- `create_calendar_event` — Requires approval\n"
            "- `send_email` — Requires approval"
        )

    st.header("Autonomous AI Meeting Assistant")
    st.caption(
        "Ask me to check your availability, propose open slots, draft emails, send emails, or book meetings. "
        "Calendar invites and outgoing emails always pause for your review."
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    render_approval_cards(st.session_state.backend_url)

    is_waiting = len(st.session_state.pending_interrupts) > 0
    prompt = st.chat_input(
        "Approve, edit, or reject the pending action above..."
        if is_waiting
        else "e.g., Check my calendar tomorrow afternoon and book a 30-min sync with alex@example.com",
        disabled=is_waiting,
    )

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.spinner("Thinking and checking tools..."):
            data = post_json(
                f"{st.session_state.backend_url}/chat",
                {"thread_id": st.session_state.thread_id, "message": prompt},
            )
        if data is not None:
            handle_backend_response(data)
            st.rerun()


if __name__ == "__main__":
    main()
