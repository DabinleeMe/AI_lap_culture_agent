# (WIP)CultureAgent — Task 4: Agentic AI 🚧

### An autonomous agent that triages the cultural risk of global-marketing copy — and pauses for a human before anything ships.

> **Module 4 of a 4-part Cultural Intelligence Platform** (M.Sc. AI in Business, SRH Berlin).
>
> > **Status: 🚧 Work in progress.** 아직 진행 중인 프로젝트입니다. The agent runs end-to-end — 5 tools, a human-in-the-loop gate, an audit trail — and all tests pass, but it's still being actively developed. The autonomous web-grounding is only a first version, and there's more to harden.

**TL;DR:** A **LangGraph** agent that mimics the human cultural-review workflow. Give it a marketing copy and a target market; it gathers grounded evidence (Hofstede + a verified norm knowledge base + recent web search), classifies the risk (**Expected / Normal / Taboo**), proposes a localized rewrite, and stops at a **human-in-the-loop gate** for approval. It reuses the Task 3 RAG as one of its tools.

## What it does

- **5 tools:** risk classify · Hofstede lookup · verified-norm RAG (Task 3) · web search · localized rewrite
- **Grounded classification** — gathers evidence *before* judging, so it catches post-cutoff rules (e.g. Amsterdam's 2026 meat-ad ban) that a base model would wave through
- **Human-in-the-loop gate** on Taboo; the reject loop is capped at 2 revisions, then it escalates to a human
- **Audit trail** — every tool call and decision logged to `logs/audit-<run>.jsonl`

## Quick start

Requires **Python 3.11** (ChromaDB / onnxruntime compatibility).

```bash
python3.11 -m venv venv && source venv/bin/activate && pip install --upgrade pip
pip install -r requirements.txt
ollama pull llama3.2          # local model; run `ollama serve` if refused
cp .env.example .env
python -m kb.build_index      # build the verified-norm vector index
streamlit run app.py          # demo  ·  or: python -m scenarios.run_scenarios  ·  pytest -q
```

Backends switch via `.env` (no code changes): `LLM_BACKEND=ollama|groq`, `VECTOR_BACKEND=chroma|qdrant`.

## Status / roadmap

- [x] Agent graph, 5 tools, HITL gate, audit trail
- [x] 11 unit tests · 3 end-to-end scenarios passing
- [x] Architecture diagram + bilingual development-log report
- [ ] 🔨 More robust, *autonomous* web-grounding (better provider, query planning, source-trust weighting)
- [ ] 🔨 Final real-Ollama demo polish

*Architecture: `docs/architecture.svg`. The full build story (design decisions, bugs, fixes) lives in the dev-log report.*
