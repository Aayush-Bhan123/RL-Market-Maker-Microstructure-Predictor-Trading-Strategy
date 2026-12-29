# C++ Matching Engine

C++ implementation of the limit order book and matching engine, with Python bindings via pybind11.
It follows the same rules as the Python book in `src/lob/order_book.py`, and `tests/test_order_book.py`
checks that both do the same thing on random order flow.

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

## Building

### Prerequisites

```bash
# Install pybind11
pip3 install pybind11

# Or install system dependencies
# macOS:
brew install cmake

# Linux:
sudo apt-get install cmake build-essential
```

### Build Options

#### Option 1: Using setup.py (Recommended)

```bash
cd core/cpp
python3 setup.py build_ext --inplace
```

This will create `matching_engine_core.so` (or `.dylib` on macOS) in the current directory.

#### Option 2: Using CMake

```bash
cd core/cpp
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR=$(python3 -m pybind11 --cmakedir)
make && cp matching_engine_core*.so ..
```

#### Option 3: Using build script

```bash
cd core/cpp
chmod +x build.sh
./build.sh
```

## Testing

```bash
python3 core/cpp/test_cpp_engine.py       # did it build?
python3 -m pytest tests/test_order_book.py  # does it match the Python book?
```

## Usage from Python

### Basic Usage

```python
import matching_engine_core as mec

# Create LOB
lob = mec.LimitOrderBook(tick_size=0.01, max_levels=20)

# Create order
order = mec.Order()
order.order_id = "order_1"
order.client_id = "client_1"
order.side = "buy"
order.type = "limit"
order.price = 100.0
order.size = 10

# Add order: returns the fills of both sides of each trade, so check client_id
fills = lob.add_order(order)

# Get book snapshot
snapshot = lob.get_book_snapshot(levels=10)
print(f"Best bid: {snapshot.best_bid}, Best ask: {snapshot.best_ask}")
```

### Drop-in Replacement

The Python wrapper (`src/lob/order_book_cpp.py`) provides a drop-in replacement:

```python
# Automatically uses C++ if available, falls back to Python
from src.lob.order_book_cpp import LimitOrderBook

lob = LimitOrderBook()
# Same interface as the Python version
```

## Integration with Trading Interface

To use the C++ engine in the trading interface:

```python
# In src/interface/trading_interface.py
# Change:
from ..lob.order_book import LimitOrderBook

# To:
from ..lob.order_book_cpp import LimitOrderBook
```

The wrapper automatically falls back to Python if C++ is not available.

## Architecture

```
Python Layer (Strategy, Interface)
    ↓
Python Wrapper (order_book_cpp.py)
    ↓ pybind11
C++ Core (matching_engine.cpp)
    ↓
Matching logic (std::map of price levels, std::deque per level)
```

## Development

### File Structure

```
core/cpp/
├── matching_engine.h      # C++ header
├── matching_engine.cpp    # C++ implementation
├── bindings.cpp           # Python bindings
├── CMakeLists.txt         # CMake build config
├── setup.py               # setuptools build
├── build.sh               # Build script
├── test_cpp_engine.py     # Build check
├── benchmark.py           # C++ against Python
└── README.md              # This file
```

### Adding Features

1. Add C++ implementation in `matching_engine.cpp`
2. Add Python bindings in `bindings.cpp`
3. Update Python wrapper in `src/lob/order_book_cpp.py`
4. Rebuild: `python3 setup.py build_ext --inplace`
5. Test: `python3 test_cpp_engine.py`

## Troubleshooting

### Import Error

If you get `ImportError: No module named 'matching_engine_core'`:

1. Make sure you've built the extension:
   ```bash
   cd core/cpp
   python3 setup.py build_ext --inplace
   ```

2. Check that the `.so` file exists in `core/cpp/`. `src/lob/order_book_cpp.py` finds it there; to
   import `matching_engine_core` directly, add `core/cpp` to `sys.path`.

### Build Errors

- **Missing pybind11**: `pip3 install pybind11`
- **Missing compiler**: Install Xcode (macOS) or build-essential (Linux)
- **C++17 not supported**: Update your compiler (GCC 7+, Clang 5+)

## Possible next steps

1. Use it in the trading interface (see above); it is not used by default
2. Pass orders to C++ without building Python objects, which is where most of the time goes
