"""Unit tests for the tool library (required: each tool independently testable).
Run: pytest -q   (uses the offline fake LLM backend from conftest.py)
"""
import pytest

from agent import tools


# --- Tool 1: classifier ------------------------------------------------------
def test_classify_flags_taboo():
    out = tools.classify_cultural_risk(
        "€49 flights — escape the city this weekend!", "Netherlands")
    assert out["risk"] == "Taboo"
    assert set(out) == {"risk", "topic", "intent", "rationale"}


def test_classify_marks_safe_copy_normal():
    out = tools.classify_cultural_risk(
        "Freshly roasted, ethically sourced coffee.", "Germany")
    assert out["risk"] == "Normal"


def test_classify_is_grounded_ban_evidence_forces_taboo():
    """Ordinary-looking copy must be flagged Taboo when the evidence shows the
    market restricts it — this is the 'taboo drift' catch."""
    out = tools.classify_cultural_risk(
        copy="Premium sedan — book your test drive today.",
        culture="Netherlands",
        evidence="Amsterdam bans fossil-fuel car ads in public spaces (2026).")
    assert out["risk"] == "Taboo"


# --- Tool 2: Hofstede lookup -------------------------------------------------
def test_hofstede_lookup_known_country():
    out = tools.hofstede_lookup("India")
    assert out["country"] == "India"
    assert out["uai"] == 40 and out["idv"] == 48


def test_hofstede_lookup_alias():
    assert tools.hofstede_lookup("Amsterdam")["country"] == "Netherlands"


def test_hofstede_lookup_missing_raises():
    with pytest.raises(LookupError):
        tools.hofstede_lookup("Atlantis")


# --- Tool 4: web search (failure handling) -----------------------------------
def test_web_search_simulated_failure_degrades():
    out = tools.web_search("anything", simulate_failure=True)
    assert out["ok"] is False and out["evidence"] == ""


# --- Tool 5: rewrite ---------------------------------------------------------
def test_rewrite_returns_adapted_copy():
    out = tools.generate_localized_rewrite(
        copy="Genuine leather luxury.", culture="India", risk="Taboo",
        topic="leather", evidence="VERIFIED NORMS: leather is sensitive.")
    assert out["rewrite"] and "India" in out["rewrite"]
    assert out["notes"]


def test_classify_handles_unparseable_output_failsafe(monkeypatch):
    """If the LLM returns junk (hallucination), classify must fail SAFE to
    Taboo (human review), not crash — required failure handling."""
    import agent.llm as llm
    monkeypatch.setattr(llm, "FAKE_RESPONDER", lambda m: "sorry, I can't do that")
    out = tools.classify_cultural_risk("Any copy.", "Germany")
    assert out["risk"] == "Taboo"


# --- JSON extraction helper --------------------------------------------------
def test_extract_json_tolerates_code_fence():
    assert tools._extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_handles_brace_inside_string():
    out = tools._extract_json('here you go: {"rationale": "uses {curly} text"} thanks')
    assert out["rationale"] == "uses {curly} text"
