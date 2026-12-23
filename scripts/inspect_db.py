"""Inspect LangGraph SQLite checkpoints, conversation history, tool calls, and HITL interrupts.

Usage:
    python -m scripts.inspect_db
    python -m scripts.inspect_db <thread_id>
    python -m scripts.inspect_db <thread_id> --db checkpoints.sqlite
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "checkpoints.sqlite"


def _resolve_db_path(db_arg: str | None) -> Path:
    if not db_arg:
        return DEFAULT_DB_PATH
    candidate = Path(db_arg)
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    return (PROJECT_ROOT / candidate).resolve()


def _extract_status_and_interrupts(
    conn: sqlite3.Connection,
    saver: SqliteSaver,
    thread_id: str,
) -> tuple[str, list[dict[str, Any]], dict[str, Any] | None]:
    """Return (status, normalized_interrupts, latest_checkpoint_tuple)."""
    cp_tuple = saver.get_tuple({"configurable": {"thread_id": thread_id}})
    if cp_tuple is None:
        return "not_found", [], None

    checkpoint = cp_tuple.checkpoint or {}
    pending_writes = cp_tuple.pending_writes or []

    interrupts: list[dict[str, Any]] = []
    for _task_id, channel, value in pending_writes:
        if channel == "__interrupt__":
            items = value if isinstance(value, (list, tuple)) else [value]
            for item in items:
                payload = item.value if hasattr(item, "value") else item
                if isinstance(payload, dict) and "action_requests" in payload:
                    for idx, action in enumerate(payload.get("action_requests", [])):
                        review_cfgs = payload.get("review_configs", [])
                        cfg = review_cfgs[idx] if idx < len(review_cfgs) else {}
                        interrupts.append(
                            {
                                "name": action.get("name"),
                                "args": action.get("args"),
                                "allowed_decisions": cfg.get(
                                    "allowed_decisions", ["approve", "edit", "reject"]
                                ),
                            }
                        )
                else:
                    interrupts.append(payload if isinstance(payload, dict) else {"value": str(payload)})

    if interrupts:
        status = "waiting_for_approval"
    else:
        # Check if the latest checkpoint still has pending sends/next tasks
        metadata = cp_tuple.metadata or {}
        if metadata.get("step", -1) >= 0 and checkpoint.get("channel_values", {}).get("messages"):
            status = "completed"
        else:
            status = "idle"

    return status, interrupts, {
        "checkpoint": checkpoint,
        "metadata": cp_tuple.metadata or {},
        "config": cp_tuple.config or {},
        "ts": checkpoint.get("ts"),
    }


def list_threads(db_path: Path) -> list[dict[str, Any]]:
    """Return summary metadata for every thread stored in checkpoints.sqlite."""
    if not db_path.exists():
        return []

    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='checkpoints'"
        )
        if not cur.fetchone():
            return []

        cur.execute(
            "SELECT thread_id, COUNT(*), MAX(checkpoint_id) "
            "FROM checkpoints GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC"
        )
        rows = cur.fetchall()
        saver = SqliteSaver(conn)

        summaries: list[dict[str, Any]] = []
        for thread_id, cp_count, _latest_id in rows:
            status, interrupts, info = _extract_status_and_interrupts(conn, saver, thread_id)
            msgs = (
                info["checkpoint"].get("channel_values", {}).get("messages", [])
                if info
                else []
            )
            summaries.append(
                {
                    "thread_id": thread_id,
                    "status": status,
                    "message_count": len(msgs),
                    "checkpoint_count": cp_count,
                    "pending_interrupts": len(interrupts),
                    "updated_at": info["ts"] if info else None,
                }
            )
        return summaries
    finally:
        conn.close()


def inspect_thread(db_path: Path, thread_id: str) -> dict[str, Any] | None:
    """Load the full conversation messages, tool calls, and HITL state for one thread."""
    if not db_path.exists():
        return None

    conn = sqlite3.connect(str(db_path))
    try:
        saver = SqliteSaver(conn)
        status, interrupts, info = _extract_status_and_interrupts(conn, saver, thread_id)
        if status == "not_found" or info is None:
            return None

        raw_msgs = info["checkpoint"].get("channel_values", {}).get("messages", [])
        messages: list[dict[str, Any]] = []
        for msg in raw_msgs:
            entry: dict[str, Any] = {
                "type": type(msg).__name__,
                "content": getattr(msg, "content", ""),
            }
            tool_calls = getattr(msg, "tool_calls", None)
            if tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.get("id"),
                        "name": tc.get("name"),
                        "args": tc.get("args"),
                    }
                    for tc in tool_calls
                ]
            tool_name = getattr(msg, "name", None)
            if tool_name and entry["type"] == "ToolMessage":
                entry["tool_name"] = tool_name
            messages.append(entry)

        return {
            "thread_id": thread_id,
            "status": status,
            "updated_at": info["ts"],
            "step": info["metadata"].get("step"),
            "interrupts": interrupts,
            "messages": messages,
        }
    finally:
        conn.close()


def _print_thread_list(db_path: Path) -> None:
    threads = list_threads(db_path)
    print(f"Database: {db_path}")
    if not threads:
        print("No threads found.")
        return

    print(f"Found {len(threads)} thread(s):\n")
    for item in threads:
        pending = f" | pending_interrupts={item['pending_interrupts']}" if item["pending_interrupts"] else ""
        print(
            f"- {item['thread_id']} | status={item['status']} "
            f"| messages={item['message_count']} | checkpoints={item['checkpoint_count']}"
            f"{pending} | updated={item['updated_at']}"
        )


def _print_thread_detail(db_path: Path, thread_id: str) -> int:
    data = inspect_thread(db_path, thread_id)
    if data is None:
        print(f"Thread '{thread_id}' not found in {db_path}.")
        threads = list_threads(db_path)
        if threads:
            print("\nAvailable thread IDs:")
            for item in threads:
                print(f"  - {item['thread_id']} (status={item['status']})")
        return 1

    print("=" * 72)
    print(f"Thread ID : {data['thread_id']}")
    print(f"Status    : {data['status']}")
    print(f"Updated   : {data['updated_at']}")
    print(f"Step      : {data['step']}")
    print("=" * 72)

    if data["interrupts"]:
        print("\nPENDING HUMAN REVIEW / INTERRUPT PAYLOAD:")
        print(json.dumps(data["interrupts"], indent=2, default=str))

    print(f"\nMESSAGES ({len(data['messages'])}):")
    for idx, msg in enumerate(data["messages"], start=1):
        role_label = msg["type"]
        if msg.get("tool_name"):
            role_label += f" ({msg['tool_name']})"
        print(f"\n[{idx}] {role_label}")
        content = msg.get("content")
        if content:
            print(f"  {content}")
        if msg.get("tool_calls"):
            print("  tool_calls:")
            print("  " + json.dumps(msg["tool_calls"], indent=2, default=str).replace("\n", "\n  "))

    print()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect LangGraph SQLite checkpoints for the AI Meeting Assistant."
    )
    parser.add_argument(
        "thread_id",
        nargs="?",
        help="Optional thread_id to inspect in detail. Omit to list all threads.",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Path to checkpoints.sqlite (defaults to project root checkpoints.sqlite).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output raw JSON instead of formatted text.",
    )
    args = parser.parse_args(argv)
    db_path = _resolve_db_path(args.db)

    if not args.thread_id:
        if args.json:
            print(json.dumps(list_threads(db_path), indent=2, default=str))
            return 0
        _print_thread_list(db_path)
        return 0

    if args.json:
        data = inspect_thread(db_path, args.thread_id)
        if data is None:
            print(json.dumps({"error": f"Thread '{args.thread_id}' not found"}, indent=2))
            return 1
        print(json.dumps(data, indent=2, default=str))
        return 0

    return _print_thread_detail(db_path, args.thread_id)


if __name__ == "__main__":
    sys.exit(main())
