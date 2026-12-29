# Migration Plan: Python → Low-Latency Core

> **Status:** the C++ matching engine and its bindings exist and match the Python book
> ([core/cpp](../core/cpp/README.md)). The trading interface still uses the Python book. There is no
> Rust or OCaml version.

## Current State (Python)

All components are in Python:
- ✅ Fast to develop and iterate
- ✅ Easy to test and debug
- ✅ Good for research and prototyping
- ⚠️ Slower than compiled code; see the measured times below

## Target State (Hybrid)

Python for strategy/research, compiled language for core:
- ✅ Python: Strategy, ML, analytics
- ✅ C++/Rust/OCaml: Matching engine, order book
- ✅ Lower latency in the matching engine

## Step-by-Step Migration

### Step 1: Profile Current System (Week 1)

**Goal**: Identify bottlenecks

```bash
# Profile matching engine
python3 -m cProfile -o profile.stats scripts/simulator/run_interface.py

# Analyze
python3 -c "import pstats; p = pstats.Stats('profile.stats'); p.sort_stats('cumulative').print_stats(20)"
```

**Deliverable**: Report showing where time is spent

### Step 2: Design Interface (Week 1-2)

**Goal**: Define clean API between Python and core

**Interface Design**:
```python
# Interface to implement in C++/Rust/OCaml
class MatchingEngineCore:
    def add_order(self, order: dict) -> List[Fill]:
        """Add order, return fills"""
        pass
    
    def cancel_order(self, order_id: str) -> bool:
        """Cancel order"""
        pass
    
    def get_book_snapshot(self) -> dict:
        """Get L2 snapshot"""
        pass
```

**Deliverable**: Interface specification document

### Step 3: Implement Core (Week 2-4)

**Choose language**:
- **C++**: Most common, mature ecosystem
- **Rust**: Modern, memory-safe, growing adoption
- **OCaml**: Jane Street style, functional

**Tasks**:
1. Port `LimitOrderBook` class
2. Port matching logic
3. Implement Python bindings
4. Unit tests

**Deliverable**: Working core with Python bindings

### Step 4: Integration (Week 4-5)

**Tasks**:
1. Replace Python matching engine with core
2. Update `TradingInterface` to use core
3. Integration tests
4. Performance benchmarks

**Deliverable**: Integrated system with core matching

### Step 5: Optimization (Week 5-6)

**Tasks**:
1. Profile core implementation
2. Optimize hot paths (SIMD, lock-free)
3. Memory pool allocation
4. Cache optimization

**Deliverable**: Optimized core meeting latency targets

## Performance Benchmarks

Measured per call, the C++ book is 2 to 17 times faster than the Python one when called directly, but
slower at adding orders through its Python wrapper, where converting each order costs more than the
matching. Table and benchmark: [core/cpp/README.md](../core/cpp/README.md#performance).

## Risk Mitigation

1. **Keep Python version**: Maintain as fallback
2. **Feature parity**: Ensure core matches Python behavior
3. **Extensive testing**: Unit + integration tests
4. **Gradual rollout**: Test with one strategy first

## Decision Matrix: Which Language?

| Factor | C++ | Rust | OCaml |
|--------|-----|------|-------|
| Performance | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| Development Speed | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ |
| Memory Safety | ⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| Ecosystem | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| Learning Curve | ⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ |
| Industry Adoption | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐ |

**Recommendation**: Start with **C++** (most common) or **Rust** (modern, safe)

## Example: C++ Implementation Skeleton

```cpp
// matching_engine.h
class MatchingEngine {
public:
    std::vector<Fill> add_order(const Order& order);
    bool cancel_order(const std::string& order_id);
    BookSnapshot get_book_snapshot() const;
};
```

## Testing Strategy

1. **Unit Tests**: Test core in isolation
2. **Integration Tests**: Test Python ↔ Core interface
3. **Performance Tests**: Benchmark latency/throughput
4. **Correctness Tests**: Compare output with Python version

## Timeline

- **Week 1**: Profiling and design
- **Week 2-4**: Core implementation
- **Week 4-5**: Integration
- **Week 5-6**: Optimization

**Total**: ~6 weeks for full migration

## Success Criteria

- ✅ A measured speed-up that matters to a strategy
- ✅ Feature parity with Python version
- ✅ All tests passing
- ✅ No regressions in functionality

---

**Note**: This is a significant undertaking. Only proceed if:
1. You've validated the strategy works in Python
2. Latency/throughput is actually a bottleneck
3. You have time/resources for the migration
