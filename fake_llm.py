"""Deterministic offline LLM responder — TESTS / CI ONLY.

The course requires real model calls for submission runs (LLM_BACKEND=ollama or
groq). This fake exists purely so the graph wiring, branching, and HITL loop can
be verified without a running model. Register it and set LLM_BACKEND=fake.
"""
from __future__ import annotations

import json
import re

_TABOO_HINTS = ("flight", "flights", "leather", "beef", "alcohol", "pork")
# grounded classification: a ban/restriction in the evidence forces Taboo even
# when the copy itself looks ordinary (the "taboo drift" case)
_BAN_HINTS = ("ban", "banned", "prohibit", "restricted")


def _culture(user: str) -> str:
    m = re.search(r"Target culture:\s*(.+)", user)
    return m.group(1).strip() if m else "the target market"


def fake_responder(messages: list[dict]) -> str:
    system = messages[0]["content"].lower()
    user = messages[-1]["content"]

    if "screening" in system:  # classify_cultural_risk
        # scope detection to the copy and the evidence, not the static prompt text
        m_copy = re.search(r'"""(.*?)"""', user, re.DOTALL)
        copy_text = (m_copy.group(1) if m_copy else user).lower()
        m_ev = re.search(r"cutoff\):\n(.*?)\n\nJudge", user, re.DOTALL)
        evidence_text = (m_ev.group(1) if m_ev else "").lower()
        if any(h in evidence_text for h in _BAN_HINTS):
            return json.dumps({
                "risk": "Taboo", "topic": "advertising restriction",
                "intent": "promote product",
                "rationale": "Evidence shows this category is banned/restricted "
                             "in the target market.",
            })
        if any(h in copy_text for h in _TABOO_HINTS):
            return json.dumps({
                "risk": "Taboo",
                "topic": "leather/animal products" if "leather" in copy_text
                else "air travel / high-carbon" if "flight" in copy_text
                else "restricted category",
                "intent": "promote product",
                "rationale": "Touches a culturally sensitive or restricted category.",
            })
        return json.dumps({
            "risk": "Normal", "topic": "none", "intent": "promote product",
            "rationale": "Generic benefit claim with no cultural charge.",
        })

    if "localization" in system:  # generate_localized_rewrite
        culture = _culture(user)
        return json.dumps({
            "rewrite": f"[Adapted for {culture}] Discover craftsmanship that "
                       f"respects local values — thoughtfully made, ethically "
                       f"sourced, and designed for you.",
            "notes": f"Removed the sensitive element and reframed around "
                     f"craftsmanship and shared values for {culture}.",
        })

    return json.dumps({"error": "unrecognized prompt"})
