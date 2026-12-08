"""Strictly scoped tools backed by local files in data/.

Each specialist agent receives ONLY its own list (CALENDAR_TOOLS, EXPENSE_TOOLS,
REPLY_TOOLS). There is deliberately no send_email / delete_event tool anywhere.
"""
import csv
import json
import os
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from langchain_core.tools import StructuredTool

from app.config import DATA_DIR, file_lock
from app.guardrails import redact
from app.schemas import AvailabilitySchema, CalendarEventSchema, EmailDraftSchema, ExpenseSchema

EXPENSE_HEADER = ["timestamp", "vendor", "amount", "currency", "due_date", "category"]


# ---------- tiny file "database" helpers ----------
def _path(name: str) -> Path:
    return DATA_DIR() / name


def read_json(name: str, default: Any) -> Any:
    p = _path(name)
    if not p.exists() or p.stat().st_size == 0:
        return default
    with p.open(encoding="utf-8") as f:
        return json.load(f)


def write_json(name: str, data: Any) -> None:
    """Atomic write: temp file + rename, so a crash never leaves half a JSON file."""
    p = _path(name)
    fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, p)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _span(event: dict) -> tuple[datetime, datetime]:
    start = datetime.strptime(f"{event['date']} {event['start_time']}", "%Y-%m-%d %H:%M")
    return start, start + timedelta(minutes=int(event["duration_mins"]))


# ---------- Calendar Agent tools ----------
def check_availability(date: str) -> str:
    """Return the meetings already booked on a date (YYYY-MM-DD) so you can spot conflicts."""
    with file_lock:
        events = read_json("calendar.json", [])
    booked = [e for e in events if e["date"] == date and e.get("status") != "rejected"]
    if not booked:
        return f"No meetings on {date}. The whole day is free."
    lines = []
    for e in sorted(booked, key=lambda e: e["start_time"]):
        start, end = _span(e)
        lines.append(f"- {start:%H:%M}-{end:%H:%M} {e['title']} (status: {e.get('status', 'confirmed')})")
    return f"Booked on {date}:\n" + "\n".join(lines)


def draft_calendar_event(title: str, date: str, start_time: str, duration_mins: int) -> str:
    """Save a calendar event as pending_approval (it is NOT confirmed until a human approves).
    Reports any overlap with existing meetings."""
    new = {
        "event_id": f"evt_{uuid.uuid4().hex[:8]}",
        "title": redact(title),
        "date": date,
        "start_time": start_time,
        "duration_mins": duration_mins,
        "status": "pending_approval",
        "created_at": _now(),
    }
    new_start, new_end = _span(new)
    with file_lock:
        events = read_json("calendar.json", [])
        conflicts = []
        for e in events:
            if e["date"] != date or e.get("status") == "rejected":
                continue
            s, en = _span(e)
            if new_start < en and s < new_end:  # interval overlap
                conflicts.append(e["title"])
        new["conflicts_with"] = conflicts
        events.append(new)
        write_json("calendar.json", events)
    if conflicts:
        return (f"Drafted '{new['title']}' on {date} at {start_time} for {duration_mins} min "
                f"(id {new['event_id']}, pending_approval). CONFLICT with: {', '.join(conflicts)}.")
    return (f"Drafted '{new['title']}' on {date} at {start_time} for {duration_mins} min "
            f"(id {new['event_id']}, pending_approval). No conflicts.")


# ---------- Expense Agent tool ----------
def log_expense(vendor: str, amount: float, currency: str, due_date: str, category: str) -> str:
    """Append one expense row to data/expenses.csv."""
    p = _path("expenses.csv")
    with file_lock:
        new_file = not p.exists() or p.stat().st_size == 0
        with p.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(EXPENSE_HEADER)
            w.writerow([_now(), redact(vendor), f"{amount:.2f}", currency, due_date, category])
    amt = f"{amount:.0f}" if float(amount).is_integer() else f"{amount:.2f}"
    return f"Logged {amt} {currency} expense for {vendor} ({category}), due {due_date}."


# ---------- Reply Drafter tool ----------
def save_email_draft(recipient: str, subject: str, body: str) -> str:
    """Save a reply as a DRAFT with status pending_approval and return its draft_id.
    This never sends anything; a human must approve via /api/v1/approve/{draft_id}."""
    draft_id = f"draft_{uuid.uuid4().hex[:10]}"
    with file_lock:
        drafts = read_json("drafts.json", [])
        drafts.append({
            "draft_id": draft_id,
            "recipient": recipient,
            "subject": redact(subject),   # output guardrail applied BEFORE saving
            "body": redact(body),
            "status": "pending_approval",
            "created_at": _now(),
        })
        write_json("drafts.json", drafts)
    return draft_id


# ---------- Tool objects with explicit args_schema ----------
check_availability_tool = StructuredTool.from_function(
    check_availability, name="check_availability", args_schema=AvailabilitySchema)
draft_calendar_event_tool = StructuredTool.from_function(
    draft_calendar_event, name="draft_calendar_event", args_schema=CalendarEventSchema)
log_expense_tool = StructuredTool.from_function(
    log_expense, name="log_expense", args_schema=ExpenseSchema)
save_email_draft_tool = StructuredTool.from_function(
    save_email_draft, name="save_email_draft", args_schema=EmailDraftSchema)

CALENDAR_TOOLS = [check_availability_tool, draft_calendar_event_tool]
EXPENSE_TOOLS = [log_expense_tool]
REPLY_TOOLS = [save_email_draft_tool]

# A "terminal" tool is the one that completes the worker's job; after it succeeds we
# stop instead of paying for another LLM turn just to say "done".
TERMINAL_TOOLS = {"draft_calendar_event", "log_expense", "save_email_draft"}


# ---------- Non-LLM persistence used by the escalation path & HITL endpoint ----------
def queue_escalation(trace_id: str, message: dict, reason: str, **extra: Any) -> None:
    with file_lock:
        items = read_json("escalations.json", [])
        items.append({
            "trace_id": trace_id,
            "timestamp": _now(),
            "reason": redact(reason),
            "message": {k: redact(v) if isinstance(v, str) else v for k, v in message.items()},
            "status": "awaiting_human_review",
            **extra,
        })
        write_json("escalations.json", items)


def set_draft_status(draft_id: str, approved: bool) -> dict | None:
    """Returns the updated draft, None if missing. Raises ValueError if already decided."""
    with file_lock:
        drafts = read_json("drafts.json", [])
        for d in drafts:
            if d["draft_id"] == draft_id:
                if d["status"] != "pending_approval":
                    raise ValueError(f"draft already {d['status']}")
                d["status"] = "approved_and_sent" if approved else "rejected"
                d["decided_at"] = _now()
                write_json("drafts.json", drafts)
                return d
    return None
