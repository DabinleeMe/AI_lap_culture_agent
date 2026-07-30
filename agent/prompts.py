"""Prompt templates for the LLM-backed tools.

Reuses the Task 1 / Task 3 label scheme:
  risk  : Expected | Normal | Taboo
  topic : one violated cultural topic (religion, gender, food, symbols, ...)
  intent: the ad's apparent intent/context
Structured JSON output keeps tool parsing reliable (a Task 3 technique).
"""
from __future__ import annotations

CLASSIFY_SYSTEM = (
    "You are a cultural-risk screening assistant for global marketing. "
    "You do NOT give a final verdict; you estimate risk so a human consultant "
    "can triage faster. Judge how a piece of marketing copy would land in the "
    "target culture. Respond with STRICT JSON only, no prose."
)

CLASSIFY_USER = """Target culture: {culture}
Marketing copy:
\"\"\"{copy}\"\"\"

Grounding evidence (verified cultural norms first, then recent web context —
this may include regulations enacted after your training cutoff):
{evidence}

Judge from the evidence, not only prior knowledge. If the evidence shows the
target market bans, restricts, or treats this product or message as sensitive —
even when it looks ordinary in general — classify it as "Taboo".

Return JSON with exactly these keys:
{{
  "risk": "Expected" | "Normal" | "Taboo",
  "topic": "<the single most relevant cultural topic, or 'none'>",
  "intent": "<one short phrase describing the ad's intent>",
  "rationale": "<one sentence, why this risk level>"
}}"""

REWRITE_SYSTEM = (
    "You are a localization (transcreation) specialist. You rewrite marketing "
    "copy so it respects the target culture while keeping the original intent "
    "and selling point. Ground your changes in the evidence provided. "
    "Respond with STRICT JSON only."
)

REWRITE_USER = """Target culture: {culture}
Original copy:
\"\"\"{copy}\"\"\"

Detected issue: {topic} (risk={risk})
Evidence (verified norms first, then recent web context):
{evidence}
{feedback_block}
Return JSON with exactly these keys:
{{
  "rewrite": "<the culturally adapted copy>",
  "notes": "<one sentence explaining what you changed and why>"
}}"""
