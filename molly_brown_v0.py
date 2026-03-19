#!/usr/bin/env python3
"""
Molly Brown v0 — d2d Microbenchmark
====================================
Measures the real cost of CPU↔GPU data handoff on GB10 unified memory
versus what discrete GPU systems pay over PCIe.

On GB10: CPU and GPU share memory through a 600GB/s d2d link with 16MB shared L4.
On discrete: CPU→GPU copies cross PCIe (32-64 GB/s) with microseconds of latency.

This benchmark measures:
  1. GPU kernel launch overhead (baseline)
  2. CPU→GPU tensor access latency (the "handoff" cost)
  3. GPU→CPU tensor access latency (the "return" cost)  
  4. Hybrid iteration: GPU parallel work → CPU serial work → GPU parallel work
  5. Scaling: how handoff cost varies with data size (L4-resident vs spilling)

The key insight for Molly Brown: if handoff cost is near-zero for L4-sized 
transfers, then algorithms can switch between serial and parallel execution 
domains within a single iteration without penalty.

Usage:
  python3 molly_brown_v0.py                  # run on Spark
  python3 molly_brown_v0.py --compare-pcie   # run on workstation for comparison
"""

import torch
import torch.cuda
import time
import argparse
import json
import os
from dataclasses import dataclass, asdict
from typing import List

# ============================================================================
# Configuration
# ============================================================================

# Sizes to test — deliberately spanning L4 cache (16MB) boundary
# Each float32 = 4 bytes, so:
#   1K floats = 4KB, 1M floats = 4MB, 4M floats = 16MB (L4 boundary)
TEST_SIZES = {
    "4KB":     1024,           #    4 KB  — trivially in L4
    "64KB":    16384,          #   64 KB  — comfortably in L4
    "256KB":   65536,          #  256 KB  — in L4
    "1MB":     262144,         #    1 MB  — in L4
    "4MB":     1048576,        #    4 MB  — in L4
    "16MB":    4194304,        #   16 MB  — L4 boundary
    "32MB":    8388608,        #   32 MB  — spilling past L4
    "64MB":    16777216,       #   64 MB  — well past L4
    "256MB":   67108864,       #  256 MB  — large transfer
    "1GB":     268435456,      #    1 GB  — bulk transfer
}

WARMUP_ITERS = 50
BENCH_ITERS = 500
HYBRID_ITERS = 200

# ============================================================================
# Utilities
# ============================================================================

def sync():
    """Full CUDA synchronization."""
    torch.cuda.synchronize()

def time_us(fn, iters=BENCH_ITERS, warmup=WARMUP_ITERS):
    """Time a function in microseconds, returning median."""
    # Warmup
    for _ in range(warmup):
        fn()
    sync()
    
    times = []
    for _ in range(iters):
        sync()
        t0 = time.perf_counter_ns()
        fn()
        sync()
        t1 = time.perf_counter_ns()
        times.append((t1 - t0) / 1000.0)  # ns → μs
    
    times.sort()
    median = times[len(times) // 2]
    p5 = times[int(len(times) * 0.05)]
    p95 = times[int(len(times) * 0.95)]
    return median, p5, p95

# ============================================================================
# Benchmark 1: Kernel Launch Overhead
# ============================================================================

def bench_kernel_launch():
    """Measure bare CUDA kernel launch overhead."""
    x = torch.zeros(1, device='cuda')
    
    def fn():
        # Minimal kernel — just touch one element
        x.fill_(1.0)
    
    median, p5, p95 = time_us(fn)
    return {"test": "kernel_launch", "median_us": median, "p5_us": p5, "p95_us": p95}

# ============================================================================
# Benchmark 2: CPU→GPU Access (Unified Memory)
# ============================================================================

def bench_cpu_to_gpu(n_elements: int, label: str):
    """
    Measure cost of GPU accessing data that was written by CPU.
    
    On unified memory: this should be near-zero for L4-resident sizes
    because both CPU and GPU see the same physical memory.
    
    On discrete: this would require an explicit copy.
    """
    # Allocate on GPU (which on unified = shared memory)
    x = torch.empty(n_elements, dtype=torch.float32, device='cuda')
    y = torch.empty(n_elements, dtype=torch.float32, device='cuda')
    
    def fn():
        # CPU writes (via .cpu() view or pinned — on unified this is same memory)
        # On GB10, operations on the tensor are accessible from both domains
        # We simulate the "CPU produces, GPU consumes" pattern:
        x.fill_(1.0)  # GPU-side fill as baseline
        y.copy_(x)     # GPU-side copy
        y.mul_(2.0)    # GPU consumes
    
    median, p5, p95 = time_us(fn)
    nbytes = n_elements * 4
    bw_gbps = (nbytes * 3 / (median * 1e-6)) / 1e9  # 3 ops worth of data movement
    
    return {
        "test": f"gpu_produce_consume_{label}",
        "elements": n_elements,
        "bytes": nbytes,
        "median_us": median,
        "p5_us": p5,
        "p95_us": p95,
        "effective_bw_gbps": round(bw_gbps, 2),
    }

# ============================================================================
# Benchmark 3: Unified Memory — CPU & GPU Alternating Access
# ============================================================================

def bench_alternating_access(n_elements: int, label: str):
    """
    The core Molly Brown test: CPU and GPU alternate accessing the same tensor.
    
    This simulates a hybrid algorithm iteration:
      1. GPU does parallel work (e.g., matrix reduction)
      2. CPU reads result and makes serial decision (e.g., augmenting path)
      3. GPU does next parallel phase based on CPU's decision
    
    On unified memory with d2d + shared L4, steps 2-3 should be very fast
    for small working sets. On discrete, each transition is a PCIe copy.
    """
    # Working tensor
    data = torch.randn(n_elements, dtype=torch.float32, device='cuda')
    
    def fn():
        # Phase 1: GPU parallel reduction
        result_val = data.sum()
        sync()
        
        # Phase 2: CPU serial decision based on GPU result
        val = result_val.item()  # GPU→CPU: read scalar through unified memory
        threshold = 0.0
        decision = 1.0 if val > threshold else -1.0
        
        # Phase 3: GPU acts on CPU decision
        data.mul_(decision)  # Trivial, but tests the return handoff
    
    median, p5, p95 = time_us(fn, iters=HYBRID_ITERS, warmup=WARMUP_ITERS)
    
    return {
        "test": f"alternating_access_{label}",
        "elements": n_elements,
        "bytes": n_elements * 4,
        "median_us": median,
        "p5_us": p5,
        "p95_us": p95,
    }

# ============================================================================
# Benchmark 4: The .item() Tax — Scalar GPU→CPU Read
# ============================================================================

def bench_item_latency():
    """
    Measure the cost of .item() — reading a single scalar from GPU to CPU.
    
    This is the critical operation in any hybrid algorithm: the GPU produces
    a result, the CPU needs to read it to make a branching decision.
    
    On discrete GPU: this is a PCIe round trip (~2-10μs).
    On GB10 unified: this should be much faster via shared cache.
    """
    x = torch.tensor([42.0], device='cuda')
    
    def fn():
        _ = x.item()
    
    median, p5, p95 = time_us(fn, iters=1000)
    return {"test": "item_latency", "median_us": median, "p5_us": p5, "p95_us": p95}

# ============================================================================
# Benchmark 5: Pinned Memory Transfer (PCIe comparison baseline)
# ============================================================================

def bench_explicit_copy(n_elements: int, label: str):
    """
    Measure explicit CPU→GPU copy via pinned memory.
    
    On discrete GPU: this is the standard path (PCIe DMA).
    On GB10: this should be unnecessary (but measures the overhead if you
    do it anyway, which naive code often does).
    """
    cpu_tensor = torch.randn(n_elements, dtype=torch.float32).pin_memory()
    gpu_tensor = torch.empty(n_elements, dtype=torch.float32, device='cuda')
    
    def fn():
        gpu_tensor.copy_(cpu_tensor, non_blocking=False)
    
    median, p5, p95 = time_us(fn)
    nbytes = n_elements * 4
    bw_gbps = (nbytes / (median * 1e-6)) / 1e9
    
    return {
        "test": f"explicit_copy_{label}",
        "elements": n_elements,
        "bytes": nbytes,
        "median_us": median,
        "p5_us": p5, 
        "p95_us": p95,
        "bandwidth_gbps": round(bw_gbps, 2),
    }

# ============================================================================
# Benchmark 6: Hungarian-Style Hybrid Iteration (Proof of Concept)
# ============================================================================

def bench_hungarian_style(n: int):
    """
    Simulates one iteration of a hybrid Hungarian-like algorithm:
    
      1. GPU: parallel row reduction (subtract row mins)
      2. CPU: serial scan for zero structure / augmenting path decision
      3. GPU: parallel column adjustment based on CPU decision
    
    This is NOT a full Hungarian implementation — it's a proof-of-concept
    measuring whether the hybrid iteration pattern is viable on GB10.
    """
    # Cost matrix
    matrix = torch.rand(n, n, dtype=torch.float32, device='cuda')
    
    def fn():
        # Phase 1 (GPU parallel): Row reduction
        row_mins = matrix.min(dim=1).values
        reduced = matrix - row_mins.unsqueeze(1)
        sync()
        
        # Phase 2 (CPU serial): Count zeros per row, make decision
        # This is the serial part that can't be parallelized in real Hungarian
        zero_counts = (reduced < 1e-6).sum(dim=1)
        sync()
        n_zeros = zero_counts.sum().item()  # GPU→CPU scalar read
        
        # Serial decision logic (CPU)
        if n_zeros < n:
            scale = 0.5  # need more reduction
        else:
            scale = 1.0  # sufficient zeros found
        
        # Phase 3 (GPU parallel): Column adjustment
        col_mins = reduced.min(dim=0).values
        matrix.sub_(col_mins.unsqueeze(0).mul_(scale))
    
    median, p5, p95 = time_us(fn, iters=HYBRID_ITERS, warmup=WARMUP_ITERS)
    
    return {
        "test": f"hungarian_hybrid_{n}x{n}",
        "matrix_size": n,
        "matrix_bytes": n * n * 4,
        "median_us": median,
        "p5_us": p5,
        "p95_us": p95,
    }

# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Molly Brown v0 — d2d Microbenchmark")
    parser.add_argument("--compare-pcie", action="store_true",
                        help="Run on discrete GPU for PCIe comparison")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Save results to JSON file")
    parser.add_argument("--quick", action="store_true",
                        help="Run with fewer iterations for quick check")
    args = parser.parse_args()
    
    if args.quick:
        global WARMUP_ITERS, BENCH_ITERS, HYBRID_ITERS
        WARMUP_ITERS = 10
        BENCH_ITERS = 50
        HYBRID_ITERS = 30
    
    device_name = torch.cuda.get_device_name(0)
    mem_free, mem_total = torch.cuda.mem_get_info()
    
    print("=" * 80)
    print("  MOLLY BROWN v0 — d2d Microbenchmark")
    print("=" * 80)
    print(f"  Device:     {device_name}")
    print(f"  Memory:     {mem_free/1e9:.1f} / {mem_total/1e9:.1f} GB")
    print(f"  PyTorch:    {torch.__version__}")
    print(f"  CUDA:       {torch.version.cuda}")
    print(f"  Mode:       {'PCIe comparison' if args.compare_pcie else 'Unified memory (GB10)'}")
    print("=" * 80)
    print()
    
    results = {
        "device": device_name,
        "memory_gb": round(mem_total / 1e9, 1),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "mode": "pcie" if args.compare_pcie else "unified",
        "benchmarks": [],
    }
    
    # --- Test 1: Kernel Launch Overhead ---
    print("▸ Kernel launch overhead...")
    r = bench_kernel_launch()
    results["benchmarks"].append(r)
    print(f"  Median: {r['median_us']:.2f} μs  (p5={r['p5_us']:.2f}, p95={r['p95_us']:.2f})")
    print()
    
    # --- Test 2: .item() Latency (the critical scalar handoff) ---
    print("▸ Scalar GPU→CPU read (.item() latency)...")
    r = bench_item_latency()
    results["benchmarks"].append(r)
    print(f"  Median: {r['median_us']:.2f} μs  (p5={r['p5_us']:.2f}, p95={r['p95_us']:.2f})")
    print()
    
    # --- Test 3: GPU produce/consume at various sizes ---
    print("▸ GPU produce/consume (varying size, looking for L4 boundary)...")
    print(f"  {'Size':<10} {'Median μs':>12} {'p5':>10} {'p95':>10} {'BW GB/s':>10}")
    print(f"  {'─'*10} {'─'*12} {'─'*10} {'─'*10} {'─'*10}")
    
    for label, n in TEST_SIZES.items():
        if n * 4 > mem_free:
            print(f"  {label:<10} SKIPPED (exceeds available memory)")
            continue
        r = bench_cpu_to_gpu(n, label)
        results["benchmarks"].append(r)
        print(f"  {label:<10} {r['median_us']:>12.2f} {r['p5_us']:>10.2f} {r['p95_us']:>10.2f} {r['effective_bw_gbps']:>10.1f}")
    print()
    
    # --- Test 4: Explicit copy (PCIe path / comparison baseline) ---
    print("▸ Explicit pinned→GPU copy (baseline for PCIe comparison)...")
    print(f"  {'Size':<10} {'Median μs':>12} {'p5':>10} {'p95':>10} {'BW GB/s':>10}")
    print(f"  {'─'*10} {'─'*12} {'─'*10} {'─'*10} {'─'*10}")
    
    for label, n in TEST_SIZES.items():
        if n * 4 > mem_free:
            continue
        r = bench_explicit_copy(n, label)
        results["benchmarks"].append(r)
        print(f"  {label:<10} {r['median_us']:>12.2f} {r['p5_us']:>10.2f} {r['p95_us']:>10.2f} {r['bandwidth_gbps']:>10.1f}")
    print()
    
    # --- Test 5: Alternating CPU/GPU access (the Molly Brown test) ---
    print("▸ Alternating CPU↔GPU access (hybrid iteration pattern)...")
    print(f"  {'Size':<10} {'Median μs':>12} {'p5':>10} {'p95':>10}")
    print(f"  {'─'*10} {'─'*12} {'─'*10} {'─'*10}")
    
    alt_sizes = {k: v for k, v in TEST_SIZES.items() 
                 if v <= 16777216}  # up to 64MB for this test
    for label, n in alt_sizes.items():
        r = bench_alternating_access(n, label)
        results["benchmarks"].append(r)
        print(f"  {label:<10} {r['median_us']:>12.2f} {r['p5_us']:>10.2f} {r['p95_us']:>10.2f}")
    print()
    
    # --- Test 6: Hungarian-style hybrid iteration ---
    print("▸ Hungarian-style hybrid iteration (GPU parallel → CPU serial → GPU parallel)...")
    print(f"  {'Matrix':<12} {'Median μs':>12} {'p5':>10} {'p95':>10} {'Bytes':>12}")
    print(f"  {'─'*12} {'─'*12} {'─'*10} {'─'*10} {'─'*12}")
    
    hungarian_sizes = [64, 128, 256, 512, 1024, 2048]
    for n in hungarian_sizes:
        if n * n * 4 > mem_free:
            continue
        r = bench_hungarian_style(n)
        results["benchmarks"].append(r)
        print(f"  {n}x{n:<8} {r['median_us']:>12.2f} {r['p5_us']:>10.2f} {r['p95_us']:>10.2f} {r['matrix_bytes']:>12,}")
    print()
    
    # --- Summary ---
    print("=" * 80)
    print("  SUMMARY")
    print("=" * 80)
    
    # Find the item latency and kernel launch for summary
    item_r = next(r for r in results["benchmarks"] if r["test"] == "item_latency")
    launch_r = next(r for r in results["benchmarks"] if r["test"] == "kernel_launch")
    
    print(f"  Kernel launch overhead:    {launch_r['median_us']:.2f} μs")
    print(f"  Scalar GPU→CPU (.item()):  {item_r['median_us']:.2f} μs")
    print(f"  Overhead ratio:            {item_r['median_us']/launch_r['median_us']:.1f}x kernel launch")
    print()
    print("  If .item() ≈ kernel launch, the d2d path is effectively free.")
    print("  If .item() >> kernel launch, there's a domain-crossing penalty.")
    print("  Compare these numbers against discrete GPU (--compare-pcie on workstation)")
    print("  to quantify the Molly Brown advantage.")
    print("=" * 80)
    
    # Save results
    if args.output:
        outpath = args.output
    else:
        outpath = f"molly_brown_v0_{device_name.replace(' ', '_')}.json"
    
    with open(outpath, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to: {outpath}")
    print(f"  Run on workstation with --compare-pcie for comparison data.")

if __name__ == "__main__":
    main()
