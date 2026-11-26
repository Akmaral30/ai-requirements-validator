"""Версия агента: номер пакета + git-тег/коммит, определяется автоматически."""

from __future__ import annotations

import subprocess

from . import __version__
from .config import PROJECT_ROOT


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), *args],
            capture_output=True, text=True, timeout=5, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def agent_version() -> str:
    """Например: «0.1.0 (v0.1.0-3-g1a2b3c4)» или «0.1.0 (1a2b3c4-dirty)»."""
    described = _git("describe", "--tags", "--always", "--dirty")
    if described:
        return f"{__version__} ({described})"
    if _git("rev-parse", "--git-dir"):
        return f"{__version__} (git без коммитов)"
    return f"{__version__} (вне git)"
