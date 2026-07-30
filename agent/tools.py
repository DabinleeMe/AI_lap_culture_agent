"""Tool library (required component #3): 5 tools the agent can call.

Each tool is a plain Python function, independently testable (see
tests/test_tools.py). The LLM-backed tools return parsed dicts; the lookup and
search tools return structured data or raise a clear error the graph can catch.
"""
from __future__ import annotations

import csv
import json
import re

from config import (HOFSTEDE_CSV, RISK_LABELS, TAVILY_API_KEY,
                    WEB_SEARCH_BACKEND, WEB_SEARCH_MAX_RESULTS)
from agent import prompts
from agent.llm import ask_llm

# Common alternate country spellings -> the name used in data/hofstede.csv
_COUNTRY_ALIASES = {
    "united states": "USA", "us": "USA", "u.s.": "USA", "america": "USA",
    "united kingdom": "UK", "britain": "UK", "england": "UK",
    "holland": "Netherlands", "the netherlands": "Netherlands",
    "amsterdam": "Netherlands", "ksa": "Saudi Arabia",
}


def _extract_json(text: str) -> dict:
    """Pull the first JSON object out of an LLM reply (tolerates code fences and
    braces that appear inside string values)."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)               # fast path: already clean JSON
    except Exception:                          # noqa: BLE001
        pass
    start = text.find("{")
    if start == -1:
        raise ValueError(f"No JSON object in LLM output: {text[:120]!r}")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:                             # ignore braces inside strings
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("Unbalanced JSON braces in LLM output")


def _ask_json(messages: list[dict], temperature: float, retries: int = 1) -> dict:
    """Call the LLM and parse JSON, retrying once with a stricter nudge if the
    model returns malformed output (LLM-hallucination failure handling)."""
    last_error = None
    for _ in range(retries + 1):
        raw = ask_llm(messages, temperature=temperature)
        try:
            return _extract_json(raw)
        except (ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            messages = messages + [{
                "role": "user",
                "content": "Your previous reply was not valid JSON. Reply with "
                           "ONLY the JSON object — no prose, no code fence."}]
    raise last_error


# --- Tool 1: cultural-risk classifier (LLM) ----------------------------------
def classify_cultural_risk(copy: str, culture: str, evidence: str = "") -> dict:
    """Return {risk, topic, intent, rationale}. risk in RISK_LABELS.
    `evidence` grounds the call so post-cutoff bans (taboo drift) are caught."""
    messages = [
        {"role": "system", "content": prompts.CLASSIFY_SYSTEM},
        {"role": "user", "content": prompts.CLASSIFY_USER.format(
            culture=culture, copy=copy, evidence=evidence or "(none provided)")},
    ]
    try:
        data = _ask_json(messages, temperature=0.0)
    except (ValueError, json.JSONDecodeError):
        # Unparseable classifier output -> fail SAFE toward human review rather
        # than silently passing risky content (required failure handling #7).
        return {"risk": "Taboo", "topic": "unparseable", "intent": "",
                "rationale": "Classifier output could not be parsed; flagged "
                             "for human review (fail-safe)."}
    risk = str(data.get("risk", "")).capitalize()
    if risk not in RISK_LABELS:
        risk = "Normal"  # safe default if the model returns something odd
    return {
        "risk": risk,
        "topic": data.get("topic", "none"),
        "intent": data.get("intent", ""),
        "rationale": data.get("rationale", ""),
    }


# --- Tool 2: Hofstede lookup (structured) ------------------------------------
def hofstede_lookup(country: str) -> dict:
    """Return the six Hofstede dimensions for a country.
    Raises LookupError if the country is not in the dataset (failure case)."""
    key = _COUNTRY_ALIASES.get(country.strip().lower(), country.strip())
    with open(HOFSTEDE_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["country"].lower() == key.lower():
                return {"country": row["country"],
                        **{k: int(v) for k, v in row.items() if k != "country"}}
    raise LookupError(f"No Hofstede scores for '{country}'")


# --- Tool 3: verified norm KB search (RAG, reused from Task 3) ----------------
def search_norm_kb(query: str) -> dict:
    """Retrieve verified cultural-norm evidence. Trust tier: HIGH (curated)."""
    from kb.vectorstore import retrieve
    context, sources = retrieve(query)
    return {"evidence": context, "sources": sources,
            "found": sources != []}


# --- Tool 4: recent web search (freshness, LOWER trust) ----------------------
def web_search(query: str, simulate_failure: bool = False) -> dict:
    """Fetch recent web context for time-sensitive rules (e.g. new ad bans).
    Trust tier: LOW. Returns {ok, evidence, results, error}. Never raises —
    the graph inspects `ok` and falls back to the KB when it is False."""
    if simulate_failure:
        return {"ok": False, "evidence": "", "results": [],
                "error": "simulated network failure"}
    try:
        if WEB_SEARCH_BACKEND == "tavily":
            results = _search_tavily(query)
        elif WEB_SEARCH_BACKEND == "off":
            return {"ok": False, "evidence": "", "results": [],
                    "error": "web search disabled"}
        else:
            results = _search_ddgs(query)
        if not results:
            return {"ok": False, "evidence": "", "results": [],
                    "error": "no results"}
        evidence = "\n".join(
            f"[W{i}] {r['title']}: {r['snippet']}"
            for i, r in enumerate(results, start=1))
        return {"ok": True, "evidence": evidence, "results": results,
                "error": ""}
    except Exception as exc:  # noqa: BLE001 - degrade gracefully, never crash
        return {"ok": False, "evidence": "", "results": [], "error": str(exc)}


def _search_ddgs(query):
    from ddgs import DDGS
    out = []
    for r in DDGS().text(query, max_results=WEB_SEARCH_MAX_RESULTS):
        out.append({"title": r.get("title", ""),
                    "snippet": r.get("body", ""),
                    "url": r.get("href", "")})
    return out


def _search_tavily(query):
    import httpx
    r = httpx.post("https://api.tavily.com/search",
                   json={"api_key": TAVILY_API_KEY, "query": query,
                         "max_results": WEB_SEARCH_MAX_RESULTS},
                   timeout=30)
    r.raise_for_status()
    return [{"title": x.get("title", ""), "snippet": x.get("content", ""),
             "url": x.get("url", "")} for x in r.json().get("results", [])]


# --- Tool 5: localization rewrite generator (LLM) ----------------------------
def generate_localized_rewrite(copy: str, culture: str, risk: str, topic: str,
                               evidence: str, feedback: str = "") -> dict:
    """Return {rewrite, notes}: culturally adapted copy grounded in evidence."""
    feedback_block = (f"\nThe PM rejected the previous rewrite with this "
                      f"feedback, address it: {feedback}\n") if feedback else ""
    messages = [
        {"role": "system", "content": prompts.REWRITE_SYSTEM},
        {"role": "user", "content": prompts.REWRITE_USER.format(
            culture=culture, copy=copy, topic=topic, risk=risk,
            evidence=evidence, feedback_block=feedback_block)},
    ]
    try:
        data = _ask_json(messages, temperature=0.4)
    except (ValueError, json.JSONDecodeError):
        return {"rewrite": "", "notes": "Rewrite could not be generated "
                "automatically; please revise manually."}
    return {"rewrite": data.get("rewrite", ""),
            "notes": data.get("notes", "")}
