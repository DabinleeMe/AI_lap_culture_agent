"""LLM backend abstraction (reused from Task 3, plus a 'fake' test backend).

ask_llm(messages) works against:
  ollama (default, local — course requirement)
  groq   (free API tier — deployment)
  fake   (deterministic, offline — unit tests & CI only; NOT for submission)

The rest of the agent only ever calls ask_llm(), so switching backends is a
one-line .env change.
"""
from __future__ import annotations

from typing import Callable, Optional

import httpx

from config import GROQ_API_KEY, GROQ_MODEL, LLM_BACKEND, OLLAMA_MODEL

# Tests can register a deterministic responder: ask_llm() will call it when
# LLM_BACKEND == "fake". This keeps the graph runnable offline without ever
# faking a *submission* run (which must use ollama/groq).
FAKE_RESPONDER: Optional[Callable[[list[dict]], str]] = None


def ask_llm(messages: list[dict], temperature: float = 0.2) -> str:
    if LLM_BACKEND == "fake":
        if FAKE_RESPONDER is None:
            raise RuntimeError("LLM_BACKEND=fake but no FAKE_RESPONDER set")
        return FAKE_RESPONDER(messages)
    if LLM_BACKEND == "groq":
        return _ask_groq(messages, temperature)
    return _ask_ollama(messages, temperature)


def _ask_ollama(messages, temperature):
    from ollama import chat
    response = chat(model=OLLAMA_MODEL, messages=messages,
                    options={"temperature": temperature})
    return response["message"]["content"]


def _ask_groq(messages, temperature):
    r = httpx.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
        json={"model": GROQ_MODEL, "messages": messages,
              "temperature": temperature},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]
