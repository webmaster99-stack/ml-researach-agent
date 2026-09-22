"""Loader for the .md prompt templates that live alongside this module."""

from __future__ import annotations

from pathlib import Path

_PROMPTS_DIR = Path(__file__).parent


def load(name: str) -> str:
    return (_PROMPTS_DIR / name).read_text(encoding="utf-8")
