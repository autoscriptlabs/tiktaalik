# Tiktaalik

**RDPA: Remote Direct Processor Access — CPU↔GPU execution migration via shared L4 cache on NVIDIA GB10**

Tiktaalik is a persistent heterogeneous kernel that migrates execution between ARM CPU and Blackwell GPU cores on the NVIDIA GB10 (DGX Spark / ASUS Ascent GX10) through the shared 16MB L4 cache. The CPU and GPU take turns executing phases of the same computation, communicating via a single cache-line "baton" — no kernel launches, no memory copies, no PCIe transfers.

Named after [*Tiktaalik roseae*](https://en.wikipedia.org/wiki/Tiktaalik), the first organism to live in both water and land — the transitional form between two worlds.

## The Result

A power iteration eigenvalue solver where:
- **GPU phase**: warp-parallel matrix-vector multiply across all 48 SMs
- **CPU phase**: normalize, compute Rayleigh quotient, check convergence
- **Migration**: L4 cache-line baton flip (~1.2μs round trip)

| Matrix Size | Tiktaalik | Traditional (cuBLAS + launch) | Speedup | Correct |
|---|---|---|---|---|
| 512×512 | **9.38 μs/iter** | 267.01 μs/iter | **28.5x** | ✓ |
| 1024×1024 | **13.44 μs/iter** | 89.70 μs/iter | **6.7x** | ✓ |
| 2048×2048 | 125.92 μs/iter | 89.57 μs/iter | 0.71x | ✓ |

The 2048×2048 case spills the 16MB L4 cache, confirming that the advantage is specifically tied to L4-resident working sets. Below L4 capacity, the creature dominates.

### Raw Baton Latency

Isolated baton round-trip measurement (no compute, no fence):

```
CPU round-trip:  ~1.1 μs (steady state)
GPU spin:        ~2800 cycles
GPU write-back:  35 cycles (~35 ns)
```

The domain crossing between CPU and GPU is **indistinguishable from a cache-line write.** There is no transfer. The processors share the same physical memory through the same cache.

## How It Works

### The Creature Model

Traditional GPU programming launches a new kernel for every operation. Each launch costs ~70μs on GB10. For algorithms with interleaved parallel and serial phases, this launch overhead dominates.

Tiktaalik eliminates launches entirely:

1. A **persistent GPU kernel** is launched once and spins on a baton flag in managed memory (L4)
2. The **CPU writes the baton** to wake the GPU, which executes its parallel phase
3. The GPU finishes, issues `__threadfence_system()`, and **writes the baton back**
4. The CPU picks up the result at cache speed, executes its serial phase, and repeats

The kernel is never re-launched. Both processors access the same physical memory. The migration cost is one cache-line write plus coherency propagation — approximately 1.2μs.

### Why GB10

The NVIDIA GB10 Grace Blackwell Superchip has a **600 GB/s die-to-die interconnect** between CPU and GPU with a **shared 16MB L4 cache**. This is not a bus. It is not PCIe. The CPU and GPU share physical SRAM.

This means:
- `__threadfence_system()` flushes GPU writes to CPU-visible memory at cache speed
- CPU stores are visible to GPU through the same coherent cache
- A volatile flag in managed memory acts as a synchronization primitive at nanosecond scale
- ARM memory ordering requires explicit fences (`dmb sy`) — included in the implementation

No previous consumer hardware has had cache-coherent CPU↔GPU shared memory with sufficient bandwidth and latency to make execution migration practical. The GB10 is the first.

### Correctness

Two correctness bugs were identified and fixed during development:

1. **`__threadfence()` vs `__threadfence_system()` in grid barrier**: Device-scope fences are insufficient for CPU visibility on GB10 when data is L4-resident. System-scope fences are required in the inter-block barrier so all blocks' writes are visible to the CPU before the baton flips.

2. **ARM weak memory ordering**: The CPU's store buffer can reorder writes — the baton write can become visible to the GPU before vector data writes complete. A self-compiling C shim provides `__sync_synchronize()` (ARM `dmb sy`) fences around baton writes.

Both bugs manifested as incorrect eigenvalues at L4-resident sizes (512, 1024) but correct results at L4-spilling sizes (2048), because main memory access forces coherency that L4 does not.

## Prior Work

This work extends the heterogeneous-ISA execution migration concept from:

- DeVuyst, Venkat, Tullsen. *"Execution Migration in a Heterogeneous-ISA Chip Multiprocessor."* ASPLOS 2012.
- Venkat, Tullsen. *"Harnessing ISA Diversity: Design of a Heterogeneous-ISA Chip Multiprocessor."* ISCA 2014.

Their work demonstrated CPU↔CPU migration between ARM and MIPS cores on simulated hardware with shared memory. They identified shared memory as a prerequisite that was ["not commonplace in heterogeneous systems."](https://www.cs.virginia.edu/venkat/papers/asplos2012.pdf)

The GB10's shared L4 cache satisfies that prerequisite for CPU↔GPU migration for the first time on commercial hardware. Tiktaalik is, to our knowledge, the first empirical demonstration of heterogeneous execution migration between CPU and GPU cores on shipping hardware.

## Hardware Requirements

- NVIDIA DGX Spark, ASUS Ascent GX10, or any GB10-based system
- CUDA 13.0+ with sm_120 support
- Python 3.10+, NumPy, PyTorch (for comparison benchmarks only)

The GB10 is available at retail from NVIDIA ($4,699), ASUS ($3,499), and other OEMs. **Any GB10 owner can reproduce these results.**

## Files

| File | Description |
|---|---|
| `nucleus_v0.py` | v0: single-block persistent kernel, proved 1.2μs baton mechanism |
| `nucleus_v1.py` | v1: 48-SM warp-parallel kernel with grid barrier, ARM fences, correct results |
| `baton_test.py` | Isolated baton round-trip measurement (no compute) |
| `molly_brown_v0.py` | Baseline benchmark: .item() latency, unified memory bandwidth, hybrid iteration patterns |
| `results/` | JSON benchmark results from NVIDIA GB10 |

## Running

```bash
# On a DGX Spark / GX10:
python3 nucleus_v1.py --n 512        # L4-resident, expect ~28x speedup
python3 nucleus_v1.py --n 1024       # L4-resident, expect ~7x speedup
python3 nucleus_v1.py --n 2048 --max-iter 1000  # Spills L4, expect ~parity

# Baseline measurements:
python3 molly_brown_v0.py            # Unified memory characterization
python3 baton_test.py                # Raw baton latency
```

## Implications

The CUDA kernel launch exists because discrete GPUs require it — the CPU and GPU have separate memory spaces, so a launch ceremony is needed to set up the execution context. On GB10, that ceremony costs 70μs but accomplishes nothing because the memory is already shared.

Tiktaalik demonstrates that on unified cache-coherent architectures, the launch can be replaced with a cache-line write. This has implications for any algorithm with interleaved parallel and serial phases:

- **Tridiagonal solvers** (Thomas algorithm): implicit PDE methods, computational fluid dynamics
- **Branch and bound**: combinatorial optimization, integer programming
- **MCMC / Bayesian inference**: serial accept/reject with parallel likelihood evaluation
- **Adaptive mesh refinement**: parallel error estimation with serial refinement decisions
- **Graph algorithms** (Hungarian, Viterbi): parallel scoring with serial traceback
- **N-body with adaptive timestepping**: parallel force computation with serial step decisions

All of these algorithms were redesigned to avoid CPU↔GPU transitions because the transition was expensive. On GB10 with RDPA, the transition costs 1.2μs. The original algorithms become viable again.

## Future Work

- **Continuous batching scheduler**: multiple creatures in flight, overlapping GPU and CPU phases across different instances (vLLM-style scheduling for heterogeneous compute)
- **Thomas algorithm / ADI solver**: the target application for implicit PDE timestepping
- **Multi-node RDPA**: extending the creature model across the 200Gbps RDMA ring connecting multiple Sparks

## License

MIT

## Author

AutoScript Labs, 2026
