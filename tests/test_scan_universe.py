"""The weekend pair scan selects only pairs the live bot can trade (2026-12-20).

The June 26 selection included pairs the bot could never trade at this account size:
INTC/AMD (one hedge leg worth ~$1,700 against a $500 cap), a negative hedge ratio
(GOOGL/META), and two pairs sharing AMD, whose bots read each other's AMD shares.
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import src.live.alpaca_paper as AP

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def su():
    key = "_live_script_scan_universe"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, REPO / "scripts" / "scan_universe.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


@pytest.mark.parametrize(
    "p1,p2,beta",
    [
        (91.27, 81.37, 3.769),  # IEF/SHY
        (248.56, 353.30, 0.58),  # PSX/VLO
        (281.68, 48.12, 4.558),  # UNP/CSX
        (1040.70, 121.76, 5.475),  # COST/WMT: blocked
        (154.22, 200.66, 0.739),  # XOM/CVX
        (50.13, 40.94, 1.412),  # OXY/DVN
        (38.0, 447.0, 3.76),  # INTC/AMD: blocked
    ],
)
def test_scanner_sizes_pairs_exactly_like_the_live_bot(su, tmp_path, p1, p2, beta):
    bot = AP.AlpacaPairsPaperBot(
        object(),
        ("AAA", "BBB"),
        signal_mode="zscore",
        use_guardrails=False,
        pair_state_dir=str(tmp_path),
    )
    pair = SimpleNamespace(hedge_ratio=beta)
    q1, q2 = bot._target_quantities(p1, p2, pair)
    assert su.live_quantities(p1, p2, beta) == bot._cap_leg_notional(q1, q2, p1, p2, pair)


def _row(pair, beta, p1, p2, score, half_life=9.0):
    s1, s2 = pair.split("/")
    return {
        "symbol1": s1,
        "symbol2": s2,
        "hedge_ratio": beta,
        "price1": p1,
        "price2": p2,
        "score": score,
        "pvalue": 0.05,
        "half_life": half_life,
    }


def test_selection_skips_pairs_the_bot_cannot_trade(su):
    ranked = [
        _row("COST/WMT", 5.475, 1040.70, 121.76, 0.92),  # one COST share is over the cap
        _row("TLT/IEF", 1.402, 80.34, 90.93, 0.80),
        _row("XOM/CVX", 0.739, 154.22, 200.66, 0.79),  # 1:1 shares vs hedge 0.739
        _row("GOOGL/META", -0.305, 300.0, 600.0, 0.70),  # negative hedge ratio
        _row("IEF/SHY", 3.766, 90.93, 81.11, 0.55),  # IEF already taken by TLT/IEF
        _row("OXY/DVN", 1.412, 50.13, 40.94, 0.50),
        _row("AXP/COF", 1.038, 302.11, 170.91, 0.40),
    ]
    selected, rejected = su.select(ranked, top=2)
    assert [f"{r['symbol1']}/{r['symbol2']}" for r in selected] == ["TLT/IEF", "OXY/DVN"]
    assert [(r["qty1"], r["qty2"], r["rank"]) for r in selected] == [(3, 4, 1), (4, 6, 2)]
    reasons = {f"{r['symbol1']}/{r['symbol2']}": r["rejected"] for r in rejected}
    assert "leg cap" in reasons["COST/WMT"] and "off the hedge ratio" in reasons["XOM/CVX"]
    assert (
        "not positive" in reasons["GOOGL/META"] and reasons["IEF/SHY"] == "shares IEF with TLT/IEF"
    )
    assert "AXP/COF" not in reasons  # never reached: top=2 already filled


def test_selection_skips_pairs_that_revert_faster_than_the_noise_floor(su):
    selected, rejected = su.select(
        [
            _row("AGG/BND", 1.369, 99.0, 73.0, 0.9, half_life=1.0),
            _row("OXY/DVN", 1.412, 50.13, 40.94, 0.5),
        ],
        top=5,
    )
    assert [r["symbol1"] for r in selected] == ["OXY"]
    assert "noise" in rejected[0]["rejected"]
