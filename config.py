"""Central configuration for the Cultural Intelligence Agent (Task 4).

Reuses the Task 3 pattern: one codebase, env-driven backend switches so the
same agent runs locally (Ollama + ChromaDB, course requirement) and deployed
(Groq API + Qdrant Cloud). Copy .env.example to .env and adjust.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Project paths -----------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
KB_SEED_DIR = BASE_DIR / "kb" / "seed"
# Overridable so the Chroma DB can live on fast local disk if the project sits
# on a network/synced drive that doesn't support SQLite's file locking.
EMBEDDING_FOLDER = os.getenv("EMBEDDING_FOLDER", str(BASE_DIR / "kb" / "embeddings"))
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"
HOFSTEDE_CSV = DATA_DIR / "hofstede.csv"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# --- LLM backend: "ollama" (local, default) | "groq" | "fake" (tests) --------
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:latest")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

# --- Vector store: "chroma" (local, course) | "qdrant" (deployment) ----------
VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "chroma")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "cultural_norms")
QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
TOP_K = int(os.getenv("TOP_K", "4"))
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "1.15"))

# --- Web search: "ddgs" (no key) | "tavily" (key) | "off" --------------------
WEB_SEARCH_BACKEND = os.getenv("WEB_SEARCH_BACKEND", "ddgs")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
WEB_SEARCH_MAX_RESULTS = int(os.getenv("WEB_SEARCH_MAX_RESULTS", "4"))

# --- Agent behaviour ---------------------------------------------------------
MAX_REJECT_LOOPS = int(os.getenv("MAX_REJECT_LOOPS", "2"))  # then escalate
RISK_LABELS = ("Expected", "Normal", "Taboo")
APP_NAME = "CultureAgent"
