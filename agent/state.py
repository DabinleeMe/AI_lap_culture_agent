"""Shared agent state (the "memo" every LangGraph node reads and updates)."""
from __future__ import annotations

from typing import Optional, TypedDict


class AgentState(TypedDict, total=False):
    # --- input goal ---
    run_id: str
    copy: str            # the marketing copy to screen
    culture: str         # target culture / market, e.g. "India", "Netherlands"

    # --- classification (tool 1) ---
    risk: str            # Expected | Normal | Taboo
    topic: str
    intent: str
    rationale: str

    # --- evidence gathering (tools 2-4) ---
    hofstede: dict       # Hofstede dimensions for the country
    kb_evidence: str     # verified norm evidence (RAG)
    kb_sources: list     # structured citations
    web_evidence: str    # recent web context (lower trust)
    web_ok: bool         # False -> fell back to KB (failure handling)

    # --- rewrite (tool 5) + HITL loop ---
    rewrite: str
    rewrite_notes: str
    reject_count: int
    approved: Optional[bool]
    feedback: str        # PM feedback on a rejected rewrite

    # --- outcome ---
    status: str          # passed | approved | escalated
    report: str          # human-readable summary shown at the HITL gate / end
