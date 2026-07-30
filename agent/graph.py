"""The LangGraph agent (required components #2, #4, #5, #6, #7).

Flow:
    classify -> (risk?) --safe--> pass_report -> END
                        --risky--> gather_evidence -> rewrite -> HITL gate
    HITL -> (approve?) --yes--> finalize -> END
                       --retry--> rewrite (loop, max MAX_REJECT_LOOPS)
                       --exhausted--> escalate -> END

The HITL gate uses LangGraph's interrupt(): the graph pauses and returns the
fix report to the caller (Streamlit UI or the scenario runner), which resumes
it with the PM's approve/reject decision.
"""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from config import MAX_REJECT_LOOPS
from agent import tools
from agent.audit import log_event
from agent.state import AgentState

SAFE_RISKS = {"Expected", "Normal"}


# --- Nodes -------------------------------------------------------------------
def classify_node(state: AgentState) -> dict:
    rid = state["run_id"]
    # Grounded classification: judge WITH the gathered evidence so post-cutoff
    # bans (taboo drift) are caught instead of slipping through as "Expected".
    evidence = _combined_evidence(state)
    log_event(rid, "classify", "tool_call",
              {"tool": "classify_cultural_risk", "culture": state["culture"],
               "grounded": True})
    out = tools.classify_cultural_risk(state["copy"], state["culture"], evidence)
    log_event(rid, "classify", "tool_result", out)
    return out


def route_risk(state: AgentState) -> str:
    decision = "safe" if state["risk"] in SAFE_RISKS else "risky"
    log_event(state["run_id"], "route_risk", "decision",
              {"risk": state["risk"], "branch": decision})
    return decision


def pass_report_node(state: AgentState) -> dict:
    report = (f"PASS — risk={state['risk']}. {state['rationale']} "
              f"No cultural rewrite needed; cleared at draft stage.")
    log_event(state["run_id"], "pass_report", "outcome",
              {"status": "passed", "report": report})
    return {"status": "passed", "report": report}


def gather_evidence_node(state: AgentState) -> dict:
    rid = state["run_id"]
    updates: dict = {}

    # Tool 2: Hofstede lookup (catch missing country -> failure handling)
    try:
        log_event(rid, "gather", "tool_call", {"tool": "hofstede_lookup"})
        hof = tools.hofstede_lookup(state["culture"])
        log_event(rid, "gather", "tool_result", hof)
    except LookupError as exc:
        hof = {}
        log_event(rid, "gather", "error",
                  {"tool": "hofstede_lookup", "error": str(exc)})
    updates["hofstede"] = hof

    # Tool 3: verified norm KB (HIGH trust)
    query = f"{state['culture']} {state['copy']}"
    log_event(rid, "gather", "tool_call", {"tool": "search_norm_kb"})
    kb = tools.search_norm_kb(query)
    log_event(rid, "gather", "tool_result",
              {"found": kb["found"], "n_sources": len(kb["sources"])})
    updates["kb_evidence"] = kb["evidence"]
    updates["kb_sources"] = kb["sources"]

    # Tool 4: recent web search (LOW trust) with graceful fallback to KB
    log_event(rid, "gather", "tool_call", {"tool": "web_search"})
    web = tools.web_search(
        f"{state['culture']} advertising ban restriction {state['copy'][:60]}",
        simulate_failure=state.get("simulate_web_failure", False))
    updates["web_ok"] = web["ok"]
    updates["web_evidence"] = web["evidence"]
    if web["ok"]:
        log_event(rid, "gather", "tool_result",
                  {"web_ok": True, "n_results": len(web["results"])})
    else:
        log_event(rid, "gather", "fallback",
                  {"web_ok": False, "error": web["error"],
                   "action": "fell back to verified KB evidence"})
    return updates


def _combined_evidence(state: AgentState) -> str:
    web = (state.get("web_evidence") or "").strip()
    web_block = web if state.get("web_ok") else \
        "(web search unavailable — relying on verified norms only)"
    return (f"VERIFIED NORMS (trust: HIGH):\n{state.get('kb_evidence','')}\n\n"
            f"RECENT WEB (trust: LOW):\n{web_block}")


def rewrite_node(state: AgentState) -> dict:
    rid = state["run_id"]
    log_event(rid, "rewrite", "tool_call",
              {"tool": "generate_localized_rewrite",
               "attempt": state.get("reject_count", 0) + 1})
    out = tools.generate_localized_rewrite(
        copy=state["copy"], culture=state["culture"], risk=state["risk"],
        topic=state.get("topic", ""), evidence=_combined_evidence(state),
        feedback=state.get("feedback", ""))
    log_event(rid, "rewrite", "tool_result", out)
    return {"rewrite": out["rewrite"], "rewrite_notes": out["notes"]}


def hitl_node(state: AgentState) -> dict:
    """Human-in-the-loop gate. Pauses and hands the fix report to the human."""
    rid = state["run_id"]
    report = {
        "copy": state["copy"], "culture": state["culture"],
        "risk": state["risk"], "topic": state.get("topic", ""),
        "rationale": state.get("rationale", ""),
        "rewrite": state.get("rewrite", ""),
        "rewrite_notes": state.get("rewrite_notes", ""),
        "kb_sources": state.get("kb_sources", []),
        "attempt": state.get("reject_count", 0) + 1,
    }
    log_event(rid, "hitl", "pause", {"report": report})
    # Execution stops here; caller resumes with {"approved": bool, "feedback": str}
    decision = interrupt({"type": "approval_request", "report": report})
    approved = bool(decision.get("approved"))
    feedback = decision.get("feedback", "")
    if approved:
        log_event(rid, "hitl", "resume", {"approved": True})
        return {"approved": True, "feedback": ""}
    new_count = state.get("reject_count", 0) + 1
    log_event(rid, "hitl", "resume",
              {"approved": False, "reject_count": new_count, "feedback": feedback})
    return {"approved": False, "reject_count": new_count, "feedback": feedback}


def route_approval(state: AgentState) -> str:
    if state.get("approved"):
        decision = "finalize"
    elif state.get("reject_count", 0) <= MAX_REJECT_LOOPS:
        decision = "retry"
    else:
        decision = "escalate"
    log_event(state["run_id"], "route_approval", "decision",
              {"approved": state.get("approved"),
               "reject_count": state.get("reject_count", 0),
               "branch": decision})
    return decision


def finalize_node(state: AgentState) -> dict:
    report = (f"APPROVED after {state.get('reject_count', 0)} revision(s). "
              f"Final copy: {state.get('rewrite', '')}")
    log_event(state["run_id"], "finalize", "outcome",
              {"status": "approved", "report": report})
    return {"status": "approved", "report": report}


def escalate_node(state: AgentState) -> dict:
    report = (f"ESCALATED to human consultant — auto-rewrite rejected "
              f"{state.get('reject_count', 0)} times (limit {MAX_REJECT_LOOPS}).")
    log_event(state["run_id"], "escalate", "outcome",
              {"status": "escalated", "report": report})
    return {"status": "escalated", "report": report}


# --- Graph assembly ----------------------------------------------------------
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("classify", classify_node)
    g.add_node("pass_report", pass_report_node)
    g.add_node("gather", gather_evidence_node)
    g.add_node("generate_rewrite", rewrite_node)
    g.add_node("hitl", hitl_node)
    g.add_node("finalize", finalize_node)
    g.add_node("escalate", escalate_node)

    g.add_edge(START, "gather")
    g.add_edge("gather", "classify")
    g.add_conditional_edges("classify", route_risk,
                            {"safe": "pass_report", "risky": "generate_rewrite"})
    g.add_edge("pass_report", END)
    g.add_edge("generate_rewrite", "hitl")
    g.add_conditional_edges("hitl", route_approval,
                            {"finalize": "finalize", "retry": "generate_rewrite",
                             "escalate": "escalate"})
    g.add_edge("finalize", END)
    g.add_edge("escalate", END)

    # MemorySaver checkpointer is what makes interrupt()/resume work.
    return g.compile(checkpointer=MemorySaver())
