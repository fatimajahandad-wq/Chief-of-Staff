"""Reset data/ to a known starting state.

Run:  python -m app.seed
Meetings are dated relative to today so the "tomorrow at 10 AM" conflict test
always overlaps a real meeting, whatever day you run the suite.
"""
import csv
import json
import sys
from datetime import date, timedelta
from pathlib import Path

from app.config import DATA_DIR
from app.tools import EXPENSE_HEADER


def seed(data_dir: Path | None = None, today: date | None = None) -> Path:
    d = data_dir or DATA_DIR()
    d.mkdir(parents=True, exist_ok=True)
    today = today or date.today()
    tomorrow = today + timedelta(days=1)
    meetings = [
        {"event_id": "evt_seed01", "title": "Team stand-up & sprint planning", "date": tomorrow.isoformat(),
         "start_time": "09:45", "duration_mins": 60, "status": "confirmed"},
        {"event_id": "evt_seed02", "title": "Parent-teacher STEAM showcase", "date": (today + timedelta(days=2)).isoformat(),
         "start_time": "14:00", "duration_mins": 90, "status": "confirmed"},
        {"event_id": "evt_seed03", "title": "1:1 with Director", "date": (today + timedelta(days=4)).isoformat(),
         "start_time": "11:00", "duration_mins": 30, "status": "confirmed"},
    ]
    (d / "calendar.json").write_text(json.dumps(meetings, indent=2))
    with (d / "expenses.csv").open("w", newline="") as f:
        csv.writer(f).writerow(EXPENSE_HEADER)
    (d / "drafts.json").write_text("[]")
    (d / "escalations.json").write_text("[]")
    for name in ("blocked_attempts.jsonl", "traces.jsonl"):
        (d / name).unlink(missing_ok=True)
    return d


if __name__ == "__main__":
    out = seed(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    print(f"Seeded {out}")
