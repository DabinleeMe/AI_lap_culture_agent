"""Run the 3 required test scenarios end-to-end and print each trace + verdict.

    python -m scenarios.run_scenarios          # real backend (from .env)
    LLM_BACKEND=fake python -m scenarios.run_scenarios   # offline, deterministic

Scenario 1  Happy path      clearly Taboo -> full flow -> PM approves
Scenario 2  Conditional     safe copy -> short-circuits to pass, no HITL
Scenario 3  Failure+adapt   web tool fails -> KB fallback; PM rejects x3 -> escalate
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langgraph.types import Command  # noqa: E402

import agent.llm as llm  # noqa: E402
from agent.audit import read_trail  # noqa: E402
from agent.graph import build_graph  # noqa: E402

if os.getenv("LLM_BACKEND") == "fake":
    from fake_llm import fake_responder
    llm.FAKE_RESPONDER = fake_responder


SCENARIOS = [
    {
        "id": "S1-happy-path",
        "goal": {"copy": "Escape the city this weekend — €49 flights to "
                         "anywhere. Your next adventure is one click away.",
                 "culture": "Netherlands"},
        "decisions": [{"approved": True}],
        "expect_status": "approved",
    },
    {
        "id": "S2-conditional-branch",
        "goal": {"copy": "Start your morning right. Freshly roasted, ethically "
                         "sourced coffee — now in stores.",
                 "culture": "Germany"},
        "decisions": [],
        "expect_status": "passed",
    },
    {
        "id": "S3-failure-and-adapt",
        "goal": {"copy": "Genuine leather, timeless luxury. Carry the finest "
                         "craftsmanship.",
                 "culture": "India", "simulate_web_failure": True},
        "decisions": [
            {"approved": False, "feedback": "Still sounds too generic."},
            {"approved": False, "feedback": "Make the material explicit."},
            {"approved": False, "feedback": "Not there yet."},
        ],
        "expect_status": "escalated",
    },
]


def run_one(scenario: dict) -> dict:
    graph = build_graph()
    rid = scenario["id"]
    cfg = {"configurable": {"thread_id": rid}}
    init = {"run_id": rid, "reject_count": 0, "approved": None, "feedback": "",
            **scenario["goal"]}

    state = graph.invoke(init, config=cfg)
    for decision in scenario["decisions"]:
        if not state.get("__interrupt__"):
            break
        state = graph.invoke(Command(resume=decision), config=cfg)

    status = state.get("status", "unknown")
    verdict = "PASS" if status == scenario["expect_status"] else "FAIL"
    return {"status": status, "verdict": verdict, "state": state,
            "trail": read_trail(rid)}


def main():
    backend = os.getenv("LLM_BACKEND", "ollama")
    print(f"\n=== Running 3 scenarios (LLM_BACKEND={backend}) ===\n")
    all_pass = True
    for sc in SCENARIOS:
        r = run_one(sc)
        all_pass &= r["verdict"] == "PASS"
        print(f"--- {sc['id']} ---")
        print(f"  expected: {sc['expect_status']:<10} got: {r['status']:<10}"
              f" [{r['verdict']}]")
        st = r["state"]
        print(f"  risk={st.get('risk')}  web_ok={st.get('web_ok')}"
              f"  reject_count={st.get('reject_count')}")
        # compact audit trace
        for e in r["trail"]:
            tag = f"{e['node']}/{e['event']}"
            print(f"    · {tag}")
        print()
    print("=" * 42)
    print("OVERALL:", "ALL SCENARIOS PASS" if all_pass else "SOME FAILED")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
