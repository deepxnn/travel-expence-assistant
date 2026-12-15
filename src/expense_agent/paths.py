"""Filesystem locations shared by the agent and the policy lookups."""

from pathlib import Path

KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parents[2] / "knowledge_base"
