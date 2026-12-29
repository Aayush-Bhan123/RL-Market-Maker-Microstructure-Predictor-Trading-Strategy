"""Alerts from the bot's checks: a macOS notification, and your phone if ALERT_URL is set."""

from __future__ import annotations

import os
import subprocess
import urllib.request
from typing import Callable


def notify(title: str, message: str, run: Callable = subprocess.run) -> bool:
    """True if the alert went out at least one way. It never raises."""
    if len(message) > 240:
        message = message[:237] + "..."
    url = os.environ.get("ALERT_URL", "").strip()
    pushed = bool(url) and push(url, title, message)
    return mac_notification(title, message, run) or pushed


def push(url: str, title: str, message: str) -> bool:
    """Send to an ntfy.sh topic, which the ntfy app shows on your phone."""
    title = title.encode("ascii", "replace").decode()  # it travels in an HTTP header
    try:
        request = urllib.request.Request(url, data=message.encode(), headers={"Title": title})
        with urllib.request.urlopen(request, timeout=20):
            return True
    except Exception:
        return False


def mac_notification(title: str, message: str, run: Callable = subprocess.run) -> bool:
    """False if it could not be shown (e.g. not on a Mac)"""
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
