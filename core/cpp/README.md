# C++ order book

The limit order book in C++, with Python bindings through pybind11. It follows the same rules as the
Python book in `src/lob/order_book.py`; `tests/test_order_book.py` checks that both do the same thing
on random order flow. Nothing uses it by default.

## Performance

| Operation | Python book | C++ through the wrapper | C++ called directly |
|---|---|---|---|
| Add an order that rests | 1.7 µs | 4.5 µs | 0.8 µs |
| Add an order that trades | 7.3 µs | 13.7 µs | 1.9 µs |
| Cancel an order | 1.2 µs | 0.7 µs | 0.4 µs |
| Snapshot, 10 levels a side | 14.0 µs | 2.4 µs | 0.8 µs |

Median times from `python3 core/cpp/benchmark.py` on a 2-core cloud Linux machine (Python 3.12,
g++ 13); run it on yours.

Through the Python wrapper, the C++ book is slower than the Python one at adding orders: converting
each order and fill costs more than the matching saves. It pays off for snapshots and cancels, or
when called directly.

## Build

You need a C++17 compiler (Xcode's command line tools on a Mac, `build-essential` on Debian or
Ubuntu) and pybind11.

```bash
pip install pybind11
cd core/cpp && python setup.py build_ext --inplace && cd ../..

python core/cpp/test_cpp_engine.py              # did it build?
python -m pytest tests/test_order_book.py       # does it match the Python book?
```

Or with CMake:

```bash
cd core/cpp && mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR=$(python3 -m pybind11 --cmakedir)
make && cp matching_engine_core*.so ..
```

## Use

`src/lob/order_book_cpp.py` has the same interface as the Python book, and falls back to it if the
C++ one is not built:

```python
from src.lob.order_book_cpp import CPP_AVAILABLE, LimitOrderBook

lob = LimitOrderBook()
```

To run the simulated exchange on it, change the import of `LimitOrderBook` in
`src/interface/trading_interface.py` to this one.

For full speed, call the extension directly, with `core/cpp` on `sys.path`:

```python
import matching_engine_core as mec

lob = mec.LimitOrderBook(tick_size=0.01, max_levels=20)
order = mec.Order()
order.order_id, order.client_id = "order_1", "client_1"
order.side, order.type, order.price, order.size = "buy", "limit", 100.0, 10

fills = lob.add_order(order)  # the fills of both sides of each trade, so check client_id
book = lob.get_book_snapshot(levels=10)
print(book.best_bid, book.best_ask)
```

## Change it

The matching is in `matching_engine.cpp`: a `std::map` of price levels, each with a queue of orders.
A new method also needs a binding in `bindings.cpp` and, to reach the wrapper,
`src/lob/order_book_cpp.py`. Then build again and run both checks above.
