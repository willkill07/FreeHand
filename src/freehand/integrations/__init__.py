"""Optional application integrations; the standalone runtime stays dependency-free."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from freehand.runtime.agent import Agent


def create_agent(root: Path) -> Agent:
    """Load Relay only when the person explicitly opts in for this process."""
    if os.environ.get("FREEHAND_RELAY") != "1":
        return Agent(root)
    if sys.version_info < (3, 11):
        raise RuntimeError("The Relay POC needs Python 3.11 or later")
    try:
        from freehand.integrations.nemo_relay import RelayAgent
    except ModuleNotFoundError as exc:
        if exc.name != "nemo_relay":
            raise
        raise RuntimeError("Install the Relay POC with: pip install 'freehand-ai[relay]'") from exc
    return RelayAgent(root)
