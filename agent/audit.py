"""Audit trail (required component #8).

Every tool call, input, output, and branching decision is appended as one JSON
line to logs/audit-<run_id>.jsonl — a persistent, replayable record. The
Streamlit UI and the test report both read this back.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from config import LOG_DIR


def _trail_path(run_id: str):
    return LOG_DIR / f"audit-{run_id}.jsonl"


def log_event(run_id: str, node: str, event: str, data: dict) -> None:
    """Append one structured event to this run's audit trail."""
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": run_id,
        "node": node,
        "event": event,          # e.g. tool_call, tool_result, decision, error, hitl
        "data": data,
    }
    with open(_trail_path(run_id), "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_trail(run_id: str) -> list[dict]:
    """Read the full audit trail for a run (used by UI and test report)."""
    path = _trail_path(run_id)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
