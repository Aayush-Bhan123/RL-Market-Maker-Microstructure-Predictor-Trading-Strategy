#!/usr/bin/env python3
"""
Time the C++ book against the Python one on the same orders.

"Through the wrapper" is what a caller of src/lob/order_book_cpp.py pays: it converts every
order and fill between Python and C++. "Called directly" uses the compiled module with
ready-made C++ orders.

Usage, after building the engine: python3 core/cpp/benchmark.py
"""

import os
import platform
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.lob.order_book import LimitOrderBook as PythonBook
from src.lob.order_book import Order
from src.lob.order_book_cpp import CPP_AVAILABLE
from src.lob.order_book_cpp import LimitOrderBook as CppBook

ROUNDS = 20_000
LEVELS = 20  # price levels on each side, about 10 orders each


def cpp_order(order_id, client_id, side, type, price=0.0, size=0):
    o = mec.Order()
    o.order_id, o.client_id, o.side, o.type, o.price, o.size = (
        order_id,
        client_id,
        side,
        type,
        price,
        size,
    )
    return o


def measure(book, make_order) -> dict:
    """Median microseconds per call, on a book that keeps its size; building orders is not timed"""
    rng = random.Random(0)
    ids = iter(range(10**9))

    def resting(side):
        ticks = rng.randint(1, LEVELS)
        price = 100 - ticks * 0.01 if side == "buy" else 100 + ticks * 0.01
        return make_order(f"o{next(ids)}", "maker", side, "limit", price=price, size=5)

    for _ in range(LEVELS * 10):
        book.add_order(resting("buy"))
        book.add_order(resting("sell"))

    times = {
        "Add an order that rests": [],
        "Add an order that trades": [],
        "Cancel an order": [],
        "Snapshot, 10 levels a side": [],
    }

    def timed(name, call, *args):
        start = time.perf_counter_ns()
        call(*args)
        times[name].append((time.perf_counter_ns() - start) / 1000)

    for i in range(ROUNDS):
        side, other = ("buy", "sell") if i % 2 else ("sell", "buy")
        timed("Add an order that rests", book.add_order, resting(side))
        timed(
            "Add an order that trades",
            book.add_order,
            make_order(f"o{next(ids)}", "taker", other, "market", size=5),
        )
        extra = resting(side)
        book.add_order(extra)
        timed("Cancel an order", book.cancel_order, extra.order_id)
        timed("Snapshot, 10 levels a side", book.get_book_snapshot, 10)
    return {name: statistics.median(values) for name, values in times.items()}


if __name__ == "__main__":
    if not CPP_AVAILABLE:
        sys.exit("Build the engine first: cd core/cpp && python3 setup.py build_ext --inplace")
    from src.lob.order_book_cpp import mec

    results = [
        measure(PythonBook(tick_size=0.01), Order),
        measure(CppBook(tick_size=0.01), Order),
        measure(mec.LimitOrderBook(0.01, 20), cpp_order),
    ]
    print(
        f"Median of {ROUNDS:,} calls, Python {platform.python_version()}, {platform.system()} {platform.machine()}\n"
    )
    print(
        "| Operation | Python book | C++ through the wrapper | C++ called directly |\n|---|---|---|---|"
    )
    for name in results[0]:
        print(f"| {name} | " + " | ".join(f"{r[name]:.1f} µs" for r in results) + " |")
