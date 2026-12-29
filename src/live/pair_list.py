"""Which pairs the bot trades: a command-line list, or the weekly scan's selection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

SELECTED_PAIRS = Path(__file__).resolve().parents[2] / "config" / "selected_pairs.json"
DEFAULT_PAIRS = [
    ("JPM", "BAC"), ("GS", "MS"), ("NVDA", "AMD"), ("AMZN", "MSFT"), ("XLE", "XOP"),
    ("JNJ", "PFE"), ("TLT", "IEF"), ("KO", "PEP"), ("WMT", "TGT"), ("XOM", "CVX"),
]  # fmt: skip


def parse_pairs(text: str) -> List[Tuple[str, str]]:
    """'jpm/bac, gs/ms' -> [("JPM", "BAC"), ("GS", "MS")]"""
    pairs = []
    for token in text.upper().split(","):
        first, slash, second = token.partition("/")
        if slash:
            pairs.append((first.strip(), second.strip()))
    return pairs


def load_selected_pairs() -> Optional[List[Tuple[str, str]]]:
    """The weekly scan's pairs, or None if there is no usable selection"""
    try:
        rows = json.loads(SELECTED_PAIRS.read_text())["pairs"]
        return [(row["symbol1"].upper(), row["symbol2"].upper()) for row in rows] or None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def choose_pairs(text: Optional[str] = None) -> List[Tuple[str, str]]:
    """The pairs in `text` if given, else the weekly selection, else DEFAULT_PAIRS"""
    if text:
        pairs, source = parse_pairs(text), "--pairs"
    elif selected := load_selected_pairs():
        pairs, source = selected, "config/selected_pairs.json"
    else:
        pairs, source = DEFAULT_PAIRS, "DEFAULT_PAIRS"
    print(f"Pair source: {source} ({len(pairs)} pairs)")
    return pairs
