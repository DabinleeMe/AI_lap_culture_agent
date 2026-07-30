"""Pytest setup: force the offline fake LLM backend before any agent import."""
import os
import sys
from pathlib import Path

# Make the project root importable and select the offline backend.
os.environ.setdefault("LLM_BACKEND", "fake")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import agent.llm as llm          # noqa: E402
from fake_llm import fake_responder  # noqa: E402

llm.FAKE_RESPONDER = fake_responder
