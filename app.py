"""Streamlit human-in-the-loop UI for the Cultural Intelligence Agent.

Run:  streamlit run app.py
The PM types a marketing copy + target market, the agent screens it, and when
it flags Taboo the app pauses at the HITL gate for an approve/reject decision.
"""
from __future__ import annotations

import csv
import uuid

import streamlit as st
from langgraph.types import Command

from config import HOFSTEDE_CSV, MAX_REJECT_LOOPS
from agent.audit import read_trail
from agent.graph import build_graph

st.set_page_config(page_title="CultureAgent — Task 4", page_icon="🌍",
                   layout="centered")


def _countries():
    with open(HOFSTEDE_CSV, encoding="utf-8") as f:
        return [r["country"] for r in csv.DictReader(f)]


def _reset():
    for k in ("graph", "cfg", "run_id", "state", "started"):
        st.session_state.pop(k, None)


st.title("🌍 CultureAgent")
st.caption("Cultural-risk triage agent for global marketing — Task 4 (Agentic AI). "
           "Estimates risk (Expected / Normal / Taboo), gathers grounded evidence, "
           "proposes a localized rewrite, and pauses for your approval.")

# --- Goal input --------------------------------------------------------------
with st.form("goal"):
    copy = st.text_area("Marketing copy",
                        "Escape the city this weekend — €49 flights to anywhere.")
    culture = st.selectbox("Target market", _countries())
    submitted = st.form_submit_button("Screen copy", type="primary")

if submitted:
    _reset()
    st.session_state.graph = build_graph()
    st.session_state.run_id = f"ui-{uuid.uuid4().hex[:8]}"
    st.session_state.cfg = {"configurable": {"thread_id": st.session_state.run_id}}
    st.session_state.state = st.session_state.graph.invoke(
        {"run_id": st.session_state.run_id, "copy": copy, "culture": culture,
         "reject_count": 0, "approved": None, "feedback": ""},
        config=st.session_state.cfg)
    st.session_state.started = True

# --- Render current state ----------------------------------------------------
if st.session_state.get("started"):
    state = st.session_state.state
    graph, cfg = st.session_state.graph, st.session_state.cfg

    interrupted = bool(state.get("__interrupt__"))

    if interrupted:
        report = state["__interrupt__"][0].value["report"]
        st.warning(f"⛔ HITL gate — risk flagged **{report['risk']}** "
                   f"(attempt {report['attempt']}). Your approval is required.")
        c1, c2 = st.columns(2)
        c1.metric("Risk", report["risk"])
        c2.metric("Topic", report["topic"] or "—")
        st.write("**Why:**", report["rationale"])
        st.write("**Original:**", report["copy"])
        st.success(f"**Proposed rewrite:** {report['rewrite']}")
        st.caption(f"Change notes: {report['rewrite_notes']}")
        if report["kb_sources"]:
            with st.expander("Evidence sources"):
                for s in report["kb_sources"]:
                    st.write(f"- `{s['tag']}` {s['source']} "
                             f"({s.get('culture','')}) — {s['snippet']}")

        feedback = st.text_input("Feedback (if rejecting)", "")
        a, r = st.columns(2)
        if a.button("✅ Approve", type="primary"):
            st.session_state.state = graph.invoke(
                Command(resume={"approved": True}), config=cfg)
            st.rerun()
        if r.button("🔄 Reject & revise"):
            st.session_state.state = graph.invoke(
                Command(resume={"approved": False, "feedback": feedback}),
                config=cfg)
            st.rerun()
        st.caption(f"After {MAX_REJECT_LOOPS} rejections the agent escalates to a "
                   f"human consultant instead of looping forever.")
    else:
        status = state.get("status", "unknown")
        st.subheader(f"Outcome: {status.upper()}")
        st.write(state.get("report", ""))
        if status == "escalated":
            st.info("Auto-rewrite could not satisfy the reviewer — handed to a "
                    "human consultant (honest limitation, by design).")

    # --- Audit trail ---------------------------------------------------------
    with st.expander("🧾 Audit trail (every tool call & decision)"):
        for e in read_trail(st.session_state.run_id):
            st.text(f"{e['ts']}  {e['node']}/{e['event']}  "
                    f"{str(e['data'])[:100]}")
