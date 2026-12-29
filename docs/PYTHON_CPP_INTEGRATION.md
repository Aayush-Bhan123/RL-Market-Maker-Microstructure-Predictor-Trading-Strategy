# Python + C++ Integration Guide

This guide shows how to use the C++ matching engine with the Python trading platform.

## Quick Start

### 1. Build the C++ Engine

```bash
cd core/cpp
pip3 install pybind11
python3 setup.py build_ext --inplace
```

### 2. Test the Build

```bash
python3 test_cpp_engine.py
```

### 3. Use in Python Code

```python
# Option 1: Direct import
import matching_engine_core as mec

lob = mec.LimitOrderBook()

# Option 2: Drop-in replacement (recommended)
from src.lob.order_book_cpp import LimitOrderBook

lob = LimitOrderBook()  # Uses C++ if available, Python otherwise
```

## Integration with Trading Interface

The trading interface can automatically use the C++ engine:

```python
# In src/interface/trading_interface.py, change:
from ..lob.order_book import LimitOrderBook

# To:
from ..lob.order_book_cpp import LimitOrderBook
```

The wrapper automatically:
- Uses C++ engine if available
- Falls back to Python if C++ not built
- Maintains same interface (drop-in replacement)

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

## Architecture

```
┌─────────────────────────────────┐
│  Python Trading Interface       │
│  (FastAPI, WebSocket, REST)     │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  Python Wrapper                 │
│  (order_book_cpp.py)            │
│  - Drop-in replacement          │
│  - Auto fallback to Python      │
└──────────────┬──────────────────┘
               │ pybind11
               ▼
┌─────────────────────────────────┐
│  C++ Matching Engine            │
│  (matching_engine.cpp)          │
│  - Price levels in a sorted map │
│  - One queue of orders per level│
└─────────────────────────────────┘
```

## When to Use C++

**Use C++ when:**
- ✅ Profiling shows the order book is the bottleneck
- ✅ Strategy is validated and stable
- ✅ Ready for production deployment

**Stick with Python when:**
- ⚠️ Still prototyping strategies
- ⚠️ Latency requirements are relaxed
- ⚠️ Code changes frequently
- ⚠️ Development speed > performance

## Migration Path

### Step 1: Build and Test
```bash
cd core/cpp
python3 setup.py build_ext --inplace
python3 test_cpp_engine.py
```

### Step 2: Update Imports
Change imports in `src/interface/trading_interface.py`:
```python
from ..lob.order_book_cpp import LimitOrderBook
```

### Step 3: Verify
Run the trading interface and verify it works:
```bash
python3 scripts/simulator/run_interface.py
```

### Step 4: Benchmark
```bash
python3 core/cpp/benchmark.py
```

## Troubleshooting

### C++ Engine Not Found

The wrapper automatically falls back to Python. To check:

```python
from src.lob.order_book_cpp import LimitOrderBook, CPP_AVAILABLE

print(f"C++ available: {CPP_AVAILABLE}")
```

### Build Issues

1. **Missing pybind11**: `pip3 install pybind11`
2. **Missing compiler**: Install Xcode (macOS) or build-essential (Linux)
3. **Import error**: Make sure you built: `python3 setup.py build_ext --inplace`

## Advanced: Custom C++ Features

You can extend the C++ engine with custom features:

1. Add to `matching_engine.h`:
```cpp
class LimitOrderBook {
    // ... existing code ...
    void custom_feature();  // Add your feature
};
```

2. Implement in `matching_engine.cpp`

3. Add Python binding in `bindings.cpp`:
```cpp
.def("custom_feature", &LimitOrderBook::custom_feature)
```

4. Rebuild: `python3 setup.py build_ext --inplace`

## Best Practices

1. **Keep Python interface**: Maintain compatibility
2. **Test both**: Verify C++ matches Python behavior
3. **Profile first**: Only optimize what's slow
4. **Gradual migration**: Test with one component first

## References

- **pybind11 docs**: https://pybind11.readthedocs.io/
- **C++ Core**: `core/cpp/README.md`
- **Migration Plan**: `docs/MIGRATION_PLAN.md`
