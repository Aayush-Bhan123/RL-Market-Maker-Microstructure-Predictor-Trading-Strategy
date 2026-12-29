#!/usr/bin/env python3
"""
Quick check that the C++ engine built correctly

tests/test_order_book.py holds the C++ and Python books to the same behaviour in detail;
benchmark.py compares their speed.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import matching_engine_core as mec
except ImportError as e:
    print(f"✗ Failed to import C++ matching engine: {e}")
    print("  Run: python3 setup.py build_ext --inplace")
    sys.exit(1)


def order(order_id, client_id, side, price, size):
    o = mec.Order()
    o.order_id, o.client_id, o.side, o.type, o.price, o.size = (
        order_id,
        client_id,
        side,
        "limit",
        price,
        size,
    )
    return o


def main():
    lob = mec.LimitOrderBook(tick_size=0.01, max_levels=20)
    assert lob.add_order(order("bid_1", "maker", "buy", 100.0, 5)) == []
    assert lob.add_order(order("bid_2", "maker", "buy", 99.0, 5)) == []

    # A sell at 99.95 trades with the 100.00 bid and rests; it must not reach the 99.00 bid
    fills = lob.add_order(order("ask_1", "taker", "sell", 99.95, 8))
    assert [(f.client_id, f.side, f.price, f.size) for f in fills] == [
        ("taker", "sell", 100.0, 5),
        ("maker", "buy", 100.0, 5),
    ]
    assert abs(lob.best_ask() - 99.95) < 1e-9 and lob.best_bid() == 99.0

    assert lob.cancel_order("ask_1") and lob.best_ask() is None
    print("✓ C++ engine works: matching, limit prices, both sides of a trade, cancel")


if __name__ == "__main__":
    main()
