"""The trading desk's book: its ideas, its trades and your switches, in one small file.

The bot's session reads it too, so that its 15:50 close leaves the desk's trades alone.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Set

FOLDER = Path(__file__).resolve().parents[2] / "data" / "desk"


def new() -> dict:
    return {
        "practice": False,  # may you buy the ideas of rules without a seat?
        "bonds": True,  # buy bonds for the end of every month? You said yes on January 1, 2027
        "month": "",  # the last month end you were told about,
        "month_try": "",  # the last one it tried to buy,
        "month_done": "",  # and the last one that is settled
        "scanned": "",  # the last trading day that was looked at
        "ideas": [],
        "trades": [],  # one with got = None is open
        "log": [],
        "since": 0,  # your last answer, in seconds since 1970, and the last few answers' names
        "seen": [],
    }


def read(folder: Optional[Path] = None) -> dict:
    try:
        return {**new(), **json.loads(((folder or FOLDER) / "book.json").read_text())}
    except FileNotFoundError:
        return new()


def write(book: dict, folder: Optional[Path] = None) -> None:
    folder = folder or FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    part = folder / "book.part"
    part.write_text(json.dumps(book, indent=1))
    os.replace(part, folder / "book.json")


def symbols(folder: Optional[Path] = None) -> Set[str]:
    """The stocks in the desk's open trades; none if there is no readable book"""
    try:
        return {t["symbol"] for t in read(folder)["trades"] if t["got"] is None}
    except (OSError, ValueError, KeyError):
        return set()
