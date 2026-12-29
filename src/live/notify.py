"""macOS notification for the bot's checks."""

from __future__ import annotations

import subprocess
from typing import Callable


def notify(title: str, message: str, run: Callable = subprocess.run) -> bool:
    """Show a macOS notification; False if it could not be shown (e.g. not on a Mac)."""
    if len(message) > 240:
        message = message[:237] + "..."
    # Text goes in as arguments, never into the script, so quotes in a message are harmless.
    cmd = [
        "/usr/bin/osascript",
        "-e",
        "on run argv",
        "-e",
        "display notification (item 1 of argv) with title (item 2 of argv)",
        "-e",
        "end run",
        message,
        title,
    ]
    try:
        return run(cmd, capture_output=True, timeout=20).returncode == 0
    except Exception:
        return False
