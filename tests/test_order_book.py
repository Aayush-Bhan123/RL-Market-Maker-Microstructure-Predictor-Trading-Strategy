"""Matching rules, checked on the Python book and, when it is built, on the C++ one.

Build the C++ engine with: cd core/cpp && python3 setup.py build_ext --inplace
"""

import random

import pytest

from src.lob.order_book import LimitOrderBook as PythonBook
from src.lob.order_book import Order
from src.lob.order_book_cpp import CPP_AVAILABLE
from src.lob.order_book_cpp import LimitOrderBook as CppBook

needs_cpp = pytest.mark.skipif(not CPP_AVAILABLE, reason="C++ engine not built")


@pytest.fixture(params=[PythonBook, pytest.param(CppBook, marks=needs_cpp)], ids=["python", "cpp"])
def book(request):
    return request.param(tick_size=0.01)


def order(oid, side, price=None, size=10, client="mm"):
    return Order(oid, client, side, "market" if price is None else "limit", price=price, size=size)


def trades(fills, client):
    return [(f.side, round(f.price, 2), f.size) for f in fills if f.client_id == client]


def test_a_buy_limit_never_pays_more_than_its_price(book):
    for i, price in enumerate((100.01, 100.02, 100.50)):
        book.add_order(order(f"a{i}", "sell", price))
    buy = order("b", "buy", 100.02, size=50, client="taker")

    fills = book.add_order(buy)

    assert trades(fills, "taker") == [("buy", 100.01, 10), ("buy", 100.02, 10)]
    assert buy.status == "partially_filled" and buy.remaining_size == 30
    assert round(book.best_bid(), 2) == 100.02 and round(book.best_ask(), 2) == 100.50


def test_a_sell_limit_never_takes_less_than_its_price(book):
    for i, price in enumerate((99.99, 99.98, 99.50)):
        book.add_order(order(f"b{i}", "buy", price))

    fills = book.add_order(order("s", "sell", 99.98, size=50, client="taker"))

    assert trades(fills, "taker") == [("sell", 99.99, 10), ("sell", 99.98, 10)]
    assert round(book.best_ask(), 2) == 99.98 and round(book.best_bid(), 2) == 99.50


def test_a_market_order_still_takes_every_price(book):
    for i, price in enumerate((100.01, 100.50)):
        book.add_order(order(f"a{i}", "sell", price))

    fills = book.add_order(order("m", "buy", size=15, client="taker"))

    assert trades(fills, "taker") == [("buy", 100.01, 10), ("buy", 100.50, 5)]


def test_both_sides_of_a_trade_are_reported(book):
    book.add_order(order("ask", "sell", 100.01, size=4))

    fills = book.add_order(order("m", "buy", size=3, client="taker"))

    assert trades(fills, "taker") == [("buy", 100.01, 3)]
    assert trades(fills, "mm") == [("sell", 100.01, 3)]
    assert len({f.trade_id for f in fills}) == 1
    assert trades(book.get_client_fills("mm"), "mm") == [("sell", 100.01, 3)]


def test_the_rest_of_a_partly_filled_order_can_be_cancelled(book):
    book.add_order(order("ask", "sell", 100.01, size=4))
    book.add_order(order("bid", "buy", 100.01, size=10))
    assert round(book.best_bid(), 2) == 100.01

    assert book.cancel_order("bid")
    assert book.best_bid() is None


def test_a_market_order_with_nothing_to_hit_is_rejected(book):
    lonely = order("m", "buy", size=5)
    assert book.add_order(lonely) == [] and lonely.status == "rejected"


@needs_cpp
@pytest.mark.parametrize("seed", range(5))
def test_the_cpp_book_matches_the_python_book(seed):
    rng = random.Random(seed)
    books = PythonBook(tick_size=0.01), CppBook(tick_size=0.01)
    ids = []

    def state(b, fills, o):
        snap = b.get_book_snapshot(50)
        return (
            [(f.order_id, f.client_id, f.side, f.price, f.size) for f in fills],
            o and (o.status, o.remaining_size, o.price),
            [tuple(level) for level in snap["bids"]],
            [tuple(level) for level in snap["asks"]],
            snap["mid"],
            snap["spread"],
        )

    for i in range(4000):
        if ids and rng.random() < 0.3:
            target = rng.choice(ids)
            assert books[0].cancel_order(target) == books[1].cancel_order(target)
            results = [state(b, [], b.get_order(target)) for b in books]
        else:
            spec = dict(
                side=rng.choice(["buy", "sell"]),
                size=rng.randint(1, 20),
                client=f"c{i % 4}",
                price=None if rng.random() < 0.15 else 100 + rng.randint(-160, 160) / 1600,
            )
            ids.append(f"o{i}")
            results = []
            for b in books:
                o = order(f"o{i}", **spec)
                results.append(state(b, b.add_order(o), o))
        assert results[0] == results[1], f"step {i}"
