"""The trading desk's book: its ideas, its trades and your switches, in one small file.

The bot's session reads it too, so that its 15:50 close leaves the desk's trades alone.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Set

FOLDER = Path(__file__).resolve().parents[2] / "data" / "desk"
TRIAL_FUNDS = ("SPY", "QQQ")  # each gets half of the money


def position() -> dict:
    """What the day trades have of one fund"""
    return {
        "half": "",  # the last half hour it has decided on
        "held": 0,  # shares, below zero when sold short, what one cost, and its last price
        "paid": 0.0,
        "price": 0.0,
        "asked": None,  # an order without an answer so far: its name, shares, price and reason
        "made": 0.0,  # dollars, and trades that are over
        "trips": 0,
    }


def trial() -> dict:
    """The day trades on trial (desk_trial.py)"""
    return {
        "on": True,  # you said yes to the trial on January 1, 2027, and to QQQ beside SPY on January 2
        "since": "",  # its first day, and what the account had then
        "start": 0.0,
        "day": "",  # the last day it worked
        "made": 0.0,  # dollars, and trades that are over: in all and today
        "trips": 0,
        "today": 0.0,
        "today_trips": 0,
        "slip": 0.0,  # dollars between the prices it decided on and the ones it got
        "told": "",  # the last day with an alert about the result
        "ended": "",  # why it stopped by itself
        "reported": False,
        "funds": {fund: position() for fund in TRIAL_FUNDS},
    }


def new() -> dict:
    return {
        "practice": False,  # may you buy the ideas of rules without a seat?
        "bonds": True,  # buy bonds for the end of every month? You said yes on January 1, 2027
        "month": "",  # the last month end you were told about,
        "month_try": "",  # the last one it tried to buy,
        "month_done": "",  # and the last one that is settled
        "trial": trial(),
        "scanned": "",  # the last trading day that was looked at
        "ideas": [],
        "trades": [],  # one with got = None is open
        "log": [],
        "since": 0,  # your last answer, in seconds since 1970, and the last few answers' names
        "seen": [],
    }


def read(folder: Optional[Path] = None) -> dict:
    try:
        book = {**new(), **json.loads(((folder or FOLDER) / "book.json").read_text())}
    except FileNotFoundError:
        return new()
    # A book from before QQQ joined has nothing open (the trial had not traded), so its old keys go
    kept = {k: v for k, v in book["trial"].items() if k in trial()}
    funds = {f: {**position(), **kept.get("funds", {}).get(f, {})} for f in TRIAL_FUNDS}
    return {**book, "trial": {**trial(), **kept, "funds": funds}}


def write(book: dict, folder: Optional[Path] = None) -> None:
    folder = folder or FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    part = folder / "book.part"
    part.write_text(json.dumps(book, indent=1))
    os.replace(part, folder / "book.json")


def symbols(folder: Optional[Path] = None) -> Set[str]:
    """The stocks in the desk's open trades; none if there is no readable book"""
    try:
        book = read(folder)
        mine = {t["symbol"] for t in book["trades"] if t["got"] is None}
        funds = book["trial"]["funds"]
        return mine | {f for f, x in funds.items() if x["held"] or x["asked"]}
    except (OSError, ValueError, KeyError):
        return set()
