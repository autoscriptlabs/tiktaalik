#!/usr/bin/env python3
"""
Nucleus v1 — RDPA: Multi-SM Persistent Kernel (Warp-Parallel Matvec)
======================================================================

v0 proved migration: ~1.2μs baton round trip through L4.
v1 adds: all 48 SMs, warp-parallel matvec, ARM memory fence for correctness.

The fence: ARM has weak memory ordering. CPU stores to managed memory (the
normalized vector) can reorder past the baton write. The GPU sees baton=1
before the vector data arrives in L4 → corrupted matvec → wrong eigenvalue.
Fix: __sync_synchronize() (ARM dmb sy) before every baton flip. Cost: ~ns.

Usage:
  python3 nucleus_v1.py --n 512
  python3 nucleus_v1.py --n 1024
  python3 nucleus_v1.py --n 2048
"""

import ctypes
import time
import argparse
import json
import os
import sys
import subprocess
import tempfile
import shutil

import numpy as np

# ============================================================================
# ARM Memory Fence — Self-Compiling Shim
# ============================================================================

_libfence = None

FENCE_SOURCE = r"""
#include <stdint.h>

/* Full memory barrier. On ARM: dmb sy. On x86: mfence.
   Ensures all prior stores are globally visible before return. */
void cpu_fence(void) {
    __sync_synchronize();
}

/* Fenced int32 write: barrier, write, barrier.
   Guarantees all prior stores (e.g. vector data in managed memory)
   are visible before the baton value, and the baton value is visible
   before this function returns. */
void fenced_write_i32(volatile int32_t* ptr, int32_t value) {
    __sync_synchronize();
    *ptr = value;
    __sync_synchronize();
}
"""


def _compile_fence():
    """Compile and load the memory fence shim."""
    global _libfence

    fence_dir = tempfile.mkdtemp(prefix="nucleus_fence_")
    c_path = os.path.join(fence_dir, "fence.c")
    so_path = os.path.join(fence_dir, "libfence.so")

    with open(c_path, 'w') as f:
        f.write(FENCE_SOURCE)

    result = subprocess.run(
        ["gcc", "-shared", "-O2", "-fPIC", "-o", so_path, c_path],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"Failed to compile fence: {result.stderr}")

    _libfence = ctypes.CDLL(so_path)

    # Set up fenced_write_i32 signature
    _libfence.fenced_write_i32.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
    _libfence.fenced_write_i32.restype = None

    _libfence.cpu_fence.argtypes = []
    _libfence.cpu_fence.restype = None

    return fence_dir


def fenced_baton_write(baton_ptr, value):
    """Write baton value with full memory barrier on both sides."""
    _libfence.fenced_write_i32(baton_ptr, ctypes.c_int32(value))


# ============================================================================
# CUDA Libraries
# ============================================================================

_libcuda = None
_libcudart = None


def _load_cuda_libs():
    global _libcuda, _libcudart
    for path in ["libcuda.so.1", "libcuda.so",
                 "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
                 "/usr/lib/x86_64-linux-gnu/libcuda.so.1"]:
        try:
            _libcuda = ctypes.CDLL(path)
            break
        except OSError:
            continue
    if _libcuda is None:
        raise RuntimeError("Cannot find libcuda.so")

    for path in ["libcudart.so",
                 "/usr/local/cuda/lib64/libcudart.so",
                 "/usr/local/cuda-13.0/lib64/libcudart.so"]:
        try:
            _libcudart = ctypes.CDLL(path)
            break
        except OSError:
            continue
    if _libcudart is None:
        raise RuntimeError("Cannot find libcudart.so")


def _check_cu(err, msg="CUDA driver"):
    if err != 0:
        raise RuntimeError(f"{msg}: error {err}")

def _check_rt(err, msg="CUDA runtime"):
    if err != 0:
        raise RuntimeError(f"{msg}: error {err}")


# ============================================================================
# Managed Memory
# ============================================================================

_managed_ptrs = []

def managed_alloc(shape, dtype=np.float32):
    dtype = np.dtype(dtype)
    if isinstance(shape, int):
        shape = (shape,)
    size = int(np.prod(shape))
    nbytes = size * dtype.itemsize

    ptr = ctypes.c_void_p()
    _check_rt(
        _libcudart.cudaMallocManaged(
            ctypes.byref(ptr), ctypes.c_size_t(nbytes), ctypes.c_uint(1),
        ),
        "cudaMallocManaged"
    )
    _managed_ptrs.append(ptr.value)

    ctype_map = {
        np.dtype(np.float32): ctypes.c_float,
        np.dtype(np.int32):   ctypes.c_int32,
    }
    buf = (ctype_map[dtype] * size).from_address(ptr.value)
    arr = np.frombuffer(buf, dtype=dtype).reshape(shape)
    return arr, ptr.value

def managed_cleanup():
    for ptr in _managed_ptrs:
        try:
            _libcudart.cudaFree(ctypes.c_void_p(ptr))
        except Exception:
            pass
    _managed_ptrs.clear()


# ============================================================================
# GPU Kernel Source
# ============================================================================

CREATURE_GPU_SOURCE_V1 = r"""
extern "C" {

__device__ void grid_barrier(
    volatile int* barrier_count,
    volatile int* barrier_gen,
    const int num_blocks
) {
    __syncthreads();
    if (threadIdx.x == 0) {
        // Every block must flush its vec_out writes to system scope
        // (CPU-visible through L4) BEFORE signaling arrival.
        __threadfence_system();
        int gen = *barrier_gen;
        int arrived = atomicAdd((int*)barrier_count, 1);
        if (arrived == num_blocks - 1) {
            *(int*)barrier_count = 0;
            __threadfence_system();
            *(int*)barrier_gen = gen + 1;
        } else {
            while (*barrier_gen == gen) {}
        }
    }
    __syncthreads();
}

__global__ void creature_persistent_v1(
    const float* __restrict__ matrix,
    const float* __restrict__ vec_in,
    float* __restrict__ vec_out,
    volatile int* __restrict__ baton,
    volatile int* __restrict__ barrier_count,
    volatile int* __restrict__ barrier_gen,
    const int N,
    const int num_blocks
) {
    extern __shared__ float s_vec[];

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int global_warp = blockIdx.x * warps_per_block + warp_id;
    const int total_warps = num_blocks * warps_per_block;

    while (1) {
        // All blocks poll baton
        if (threadIdx.x == 0) {
            while (baton[0] == 0) {}
        }
        __syncthreads();

        if (baton[0] == 2) return;

        // Load vec_in into shared memory
        for (int i = threadIdx.x; i < N; i += blockDim.x) {
            s_vec[i] = vec_in[i];
        }
        __syncthreads();

        // Warp-parallel matvec
        for (int row = global_warp; row < N; row += total_warps) {
            const float* r = matrix + row * N;
            float partial = 0.0f;

            for (int j = lane; j < N; j += 32) {
                partial += r[j] * s_vec[j];
            }

            partial += __shfl_down_sync(0xffffffff, partial, 16);
            partial += __shfl_down_sync(0xffffffff, partial, 8);
            partial += __shfl_down_sync(0xffffffff, partial, 4);
            partial += __shfl_down_sync(0xffffffff, partial, 2);
            partial += __shfl_down_sync(0xffffffff, partial, 1);

            if (lane == 0) {
                vec_out[row] = partial;
            }
        }

        // Grid barrier: all blocks done with compute
        grid_barrier(barrier_count, barrier_gen, num_blocks);

        // Baton back to CPU (with system fence)
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            __threadfence_system();
            baton[0] = 0;
        }

        // Barrier before re-entering spin
        grid_barrier(barrier_count, barrier_gen, num_blocks);
    }
}

} // extern "C"
"""


# ============================================================================
# Compilation & Launch
# ============================================================================

def compile_kernel(source, func_name):
    tmpdir = tempfile.mkdtemp(prefix="nucleus_")
    cu_path = os.path.join(tmpdir, "creature.cu")
    cubin_path = os.path.join(tmpdir, "creature.cubin")

    with open(cu_path, 'w') as f:
        f.write(source)

    nvcc = "/usr/local/cuda/bin/nvcc"
    for p in ["/usr/local/cuda-13.0/bin/nvcc", "/usr/local/cuda-13/bin/nvcc"]:
        if not os.path.exists(nvcc) and os.path.exists(p):
            nvcc = p

    compiled = False
    for arch in ["sm_120", "sm_100", "sm_90"]:
        cmd = [nvcc, "-cubin", f"-arch={arch}", "-o", cubin_path, cu_path]
        print(f"    nvcc -arch={arch} ... ", end="", flush=True)
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"OK ({os.path.getsize(cubin_path)} bytes)")
            compiled = True
            break
        else:
            print("failed")

    if not compiled:
        print(f"    stderr: {result.stderr[:500]}")
        raise RuntimeError("nvcc compilation failed")

    _check_cu(_libcuda.cuInit(0), "cuInit")
    ctx = ctypes.c_void_p()
    err = _libcuda.cuCtxGetCurrent(ctypes.byref(ctx))
    if err != 0 or ctx.value is None:
        _check_rt(_libcudart.cudaFree(ctypes.c_void_p(0)), "ctx init")
        _check_cu(_libcuda.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")

    module = ctypes.c_void_p()
    _check_cu(_libcuda.cuModuleLoad(ctypes.byref(module), cubin_path.encode()), "cuModuleLoad")
    func = ctypes.c_void_p()
    _check_cu(_libcuda.cuModuleGetFunction(ctypes.byref(func), module, func_name.encode()), "cuModuleGetFunction")
    print(f"    Kernel loaded: {func_name}")
    return func, module, tmpdir


def launch_kernel(func, args_ptrs, grid, block, shared_mem=0, stream=None):
    n = len(args_ptrs)
    ParamsArray = ctypes.c_void_p * n
    params = ParamsArray(*[ctypes.cast(ctypes.pointer(p), ctypes.c_void_p) for p in args_ptrs])
    _check_cu(
        _libcuda.cuLaunchKernel(
            func, grid[0], 1, 1, block[0], 1, 1,
            shared_mem,
            stream if stream else ctypes.c_void_p(0),
            params, ctypes.c_void_p(0),
        ),
        "cuLaunchKernel"
    )


def create_stream():
    stream = ctypes.c_void_p()
    _check_cu(_libcuda.cuStreamCreate(ctypes.byref(stream), 1), "cuStreamCreate")
    return stream

def sync_stream(stream):
    _check_cu(_libcuda.cuStreamSynchronize(stream), "cuStreamSynchronize")

def sync_device():
    _check_rt(_libcudart.cudaDeviceSynchronize(), "cudaDeviceSynchronize")


# ============================================================================
# Configuration
# ============================================================================

NUM_BLOCKS = 48
THREADS_PER_BLOCK = 256


# ============================================================================
# Run: Creature v1
# ============================================================================

def run_creature(N, max_iter, tol, verbose=True):
    num_blocks = NUM_BLOCKS
    warps_per_block = THREADS_PER_BLOCK // 32
    total_warps = num_blocks * warps_per_block
    shared_bytes = N * 4

    if shared_bytes > 49152:
        print(f"    N={N} exceeds shared memory capacity. Max N=12288 for v1.")
        return None

    if verbose:
        print(f"    Grid: {num_blocks} blocks × {THREADS_PER_BLOCK} threads = {num_blocks * THREADS_PER_BLOCK} threads")
        print(f"    Warps: {total_warps} (each handles ~{N/total_warps:.1f} rows)")
        print(f"    Shared memory: {shared_bytes} bytes")

    # Allocate creature body
    mat_cpu, mat_ptr = managed_alloc((N, N), np.float32)
    vin_cpu, vin_ptr = managed_alloc(N, np.float32)
    vout_cpu, vout_ptr = managed_alloc(N, np.float32)
    _, baton_ptr = managed_alloc(1, np.int32)
    _, bc_ptr = managed_alloc(1, np.int32)
    _, bg_ptr = managed_alloc(1, np.int32)

    baton = ctypes.cast(baton_ptr, ctypes.POINTER(ctypes.c_int32))
    bc = ctypes.cast(bc_ptr, ctypes.POINTER(ctypes.c_int32))
    bg = ctypes.cast(bg_ptr, ctypes.POINTER(ctypes.c_int32))

    # Initialize
    rng = np.random.RandomState(42)
    A = rng.randn(N, N).astype(np.float32)
    A = (A + A.T) / 2.0
    mat_cpu[:] = A

    x0 = rng.randn(N).astype(np.float32)
    x0 /= np.linalg.norm(x0)
    vin_cpu[:] = x0

    baton[0] = 0
    bc[0] = 0
    bg[0] = 0
    sync_device()

    # Compile kernel
    print("    Compiling creature kernel...")
    func, module, tmpdir = compile_kernel(CREATURE_GPU_SOURCE_V1, 'creature_persistent_v1')

    # Kernel args
    arg_mat = ctypes.c_void_p(mat_ptr)
    arg_vin = ctypes.c_void_p(vin_ptr)
    arg_vout = ctypes.c_void_p(vout_ptr)
    arg_baton = ctypes.c_void_p(baton_ptr)
    arg_bc = ctypes.c_void_p(bc_ptr)
    arg_bg = ctypes.c_void_p(bg_ptr)
    arg_N = ctypes.c_int(N)
    arg_nb = ctypes.c_int(num_blocks)

    # Birth
    stream = create_stream()
    launch_kernel(
        func,
        [arg_mat, arg_vin, arg_vout, arg_baton, arg_bc, arg_bg, arg_N, arg_nb],
        grid=(num_blocks,), block=(THREADS_PER_BLOCK,),
        shared_mem=shared_bytes, stream=stream,
    )
    print(f"    Creature born on {num_blocks} SMs.")
    time.sleep(0.01)

    # === Lifecycle ===
    eigenvalue = 0.0
    converged = False
    migration_ns = []
    cpu_phase_ns = []
    iteration_ns = []

    t_life_start = time.perf_counter_ns()

    for i in range(max_iter):
        t_iter_start = time.perf_counter_ns()

        # MIGRATE TO GPU (fenced baton write)
        t_mig = time.perf_counter_ns()
        fenced_baton_write(baton, 1)

        while baton[0] != 0:
            pass
        # Fence after reading GPU results to ensure we see all of vec_out
        _libfence.cpu_fence()
        t_mig_done = time.perf_counter_ns()
        migration_ns.append(t_mig_done - t_mig)

        # CPU SERIAL PHASE
        t_cpu = time.perf_counter_ns()

        # Rayleigh quotient: eigenvalue = x^T A x = dot(vin, vout)
        new_eigenvalue = float(np.dot(vin_cpu, vout_cpu))

        # Normalize output → becomes next iteration's input
        norm = np.linalg.norm(vout_cpu)
        if norm > 0:
            vout_cpu[:] = vout_cpu / norm

        residual = abs(new_eigenvalue - eigenvalue)
        eigenvalue = new_eigenvalue

        # Copy normalized output → input for next iteration
        vin_cpu[:] = vout_cpu[:]

        t_cpu_done = time.perf_counter_ns()
        cpu_phase_ns.append(t_cpu_done - t_cpu)

        t_iter_end = time.perf_counter_ns()
        iteration_ns.append(t_iter_end - t_iter_start)

        if residual < tol and i > 0:
            converged = True
            break

    # Death
    fenced_baton_write(baton, 2)
    sync_stream(stream)
    t_life_end = time.perf_counter_ns()
    n_iters = i + 1
    shutil.rmtree(tmpdir, ignore_errors=True)

    def median(xs):
        s = sorted(xs)
        return s[len(s) // 2] if s else 0

    results = {
        "method": "creature_rdpa_v1",
        "N": N,
        "matrix_bytes": N * N * 4,
        "num_blocks": num_blocks,
        "total_warps": total_warps,
        "iterations": n_iters,
        "converged": converged,
        "eigenvalue": eigenvalue,
        "residual": residual,
        "total_life_us": (t_life_end - t_life_start) / 1000,
        "median_iteration_us": median(iteration_ns) / 1000,
        "median_migration_round_trip_us": median(migration_ns) / 1000,
        "median_cpu_phase_us": median(cpu_phase_ns) / 1000,
        "p5_migration_us": sorted(migration_ns)[int(len(migration_ns)*0.05)] / 1000 if len(migration_ns) > 20 else None,
        "p95_migration_us": sorted(migration_ns)[int(len(migration_ns)*0.95)] / 1000 if len(migration_ns) > 20 else None,
        "min_migration_us": min(migration_ns) / 1000 if migration_ns else None,
        "max_migration_us": max(migration_ns) / 1000 if migration_ns else None,
    }

    if verbose:
        print(f"\n  Creature v1 (RDPA, {num_blocks} SMs, warp-parallel):")
        print(f"    Eigenvalue:       {eigenvalue:.8f}")
        print(f"    Iterations:       {n_iters} ({'converged' if converged else 'max reached'})")
        print(f"    Total life:       {results['total_life_us']:.1f} μs")
        print(f"    Per iteration:    {results['median_iteration_us']:.2f} μs (median)")
        print(f"    Migration RT:     {results['median_migration_round_trip_us']:.2f} μs (median)")
        print(f"    CPU phase:        {results['median_cpu_phase_us']:.2f} μs (median)")
        if results['p5_migration_us'] is not None:
            print(f"    Migration p5/p95: {results['p5_migration_us']:.2f} / {results['p95_migration_us']:.2f} μs")
        print(f"    Migration min:    {results['min_migration_us']:.2f} μs")

    return results


# ============================================================================
# Traditional (PyTorch)
# ============================================================================

def run_traditional(N, max_iter, tol, verbose=True):
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None

    rng = np.random.RandomState(42)
    A_np = rng.randn(N, N).astype(np.float32)
    A_np = (A_np + A_np.T) / 2.0

    A = torch.from_numpy(A_np).cuda()
    x = torch.from_numpy(rng.randn(N).astype(np.float32)).cuda()
    x = x / torch.linalg.norm(x)

    eigenvalue = 0.0
    converged = False
    iteration_ns = []

    torch.cuda.synchronize()
    t_start = time.perf_counter_ns()

    for i in range(max_iter):
        t_iter = time.perf_counter_ns()
        y = A @ x
        torch.cuda.synchronize()

        new_eigenvalue = float(torch.dot(x, y).item())
        norm_val = torch.linalg.norm(y).item()
        if norm_val > 0:
            y = y / norm_val
        torch.cuda.synchronize()

        residual = abs(new_eigenvalue - eigenvalue)
        eigenvalue = new_eigenvalue
        x = y.clone()
        torch.cuda.synchronize()
        iteration_ns.append(time.perf_counter_ns() - t_iter)

        if residual < tol and i > 0:
            converged = True
            break

    t_end = time.perf_counter_ns()
    n_iters = i + 1

    def median(xs):
        s = sorted(xs)
        return s[len(s) // 2] if s else 0

    results = {
        "method": "traditional_launch",
        "N": N,
        "iterations": n_iters,
        "converged": converged,
        "eigenvalue": eigenvalue,
        "residual": residual,
        "total_life_us": (t_end - t_start) / 1000,
        "median_iteration_us": median(iteration_ns) / 1000,
    }

    if verbose:
        print(f"\n  Traditional (PyTorch cuBLAS):")
        print(f"    Eigenvalue:       {eigenvalue:.8f}")
        print(f"    Iterations:       {n_iters} ({'converged' if converged else 'max reached'})")
        print(f"    Total life:       {results['total_life_us']:.1f} μs")
        print(f"    Per iteration:    {results['median_iteration_us']:.2f} μs (median)")

    return results


# ============================================================================
# Validation
# ============================================================================

def validate_eigenvalue(N):
    rng = np.random.RandomState(42)
    A = rng.randn(N, N).astype(np.float32)
    A = (A + A.T) / 2.0
    evals = np.linalg.eigvalsh(A)
    return float(evals[np.argmax(np.abs(evals))])


def get_device_name():
    try:
        import torch
        return torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout.strip().split('\n')[0]
    except Exception:
        pass
    return "Unknown GPU"

def get_device_memory():
    try:
        import torch
        return torch.cuda.mem_get_info()
    except Exception:
        return 0, 0


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Nucleus v1 — RDPA Multi-SM (with fence)")
    parser.add_argument("--n", type=int, default=512, help="Matrix dimension")
    parser.add_argument("--max-iter", type=int, default=200, help="Max iterations")
    parser.add_argument("--tol", type=float, default=1e-7, help="Convergence tolerance")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", "-o", type=str, default=None)
    parser.add_argument("--skip-traditional", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.n = 128
        args.max_iter = 50

    N = args.n

    # Load libraries
    _load_cuda_libs()

    print("▸ Compiling memory fence shim...")
    fence_dir = _compile_fence()
    print(f"  OK")
    print()

    device_name = get_device_name()
    mem_free, mem_total = get_device_memory()
    matrix_bytes = N * N * 4
    creature_bytes = matrix_bytes + N * 4 * 2 + 12

    print("=" * 72)
    print("  NUCLEUS v1 — RDPA: Multi-SM Warp-Parallel (with ARM fence)")
    print("=" * 72)
    print(f"  Device:          {device_name}")
    if mem_total > 0:
        print(f"  Memory:          {mem_free/1e9:.1f} / {mem_total/1e9:.1f} GB")
    print(f"  Matrix:          {N}×{N} float32 ({matrix_bytes:,} bytes)")
    print(f"  Creature body:   {creature_bytes:,} bytes")
    print(f"  L4 cache:        16,777,216 bytes (16 MB)")
    print(f"  Fits in L4:      {'YES' if creature_bytes <= 16_777_216 else 'NO — will spill'}")
    print(f"  Grid:            {NUM_BLOCKS} blocks × {THREADS_PER_BLOCK} threads")
    print(f"  Max iterations:  {args.max_iter}")
    print("=" * 72)
    print()

    # Ground truth
    print("▸ Ground truth (numpy eigvalsh)...")
    truth = validate_eigenvalue(N)
    print(f"  Dominant eigenvalue: {truth:.8f}")
    print()

    # Creature
    print("▸ Creature v1 (RDPA, warp-parallel, all SMs, fenced baton)...")
    creature_results = None
    try:
        creature_results = run_creature(N, args.max_iter, args.tol)
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()
    finally:
        managed_cleanup()

    print()

    # Traditional
    traditional_results = None
    if not args.skip_traditional:
        print("▸ Traditional (PyTorch cuBLAS)...")
        try:
            traditional_results = run_traditional(N, args.max_iter, args.tol)
        except Exception as e:
            print(f"  FAILED: {e}")

    # === Results ===
    print()
    print("=" * 72)
    print("  RESULTS")
    print("=" * 72)

    # Correctness check
    if creature_results:
        err = abs(creature_results['eigenvalue'] - truth) / max(abs(truth), 1e-30)
        status = "✓ CORRECT" if err < 1e-2 else "✗ WRONG"
        print(f"  Creature:     {creature_results['eigenvalue']:.8f}  (error {err:.2e})  {status}")

    if traditional_results:
        err = abs(traditional_results['eigenvalue'] - truth) / max(abs(truth), 1e-30)
        status = "✓ CORRECT" if err < 1e-2 else "✗ WRONG"
        print(f"  Traditional:  {traditional_results['eigenvalue']:.8f}  (error {err:.2e})  {status}")

    print(f"  Ground truth: {truth:.8f}")

    if creature_results and traditional_results:
        c = creature_results['median_iteration_us']
        t = traditional_results['median_iteration_us']
        mig = creature_results.get('median_migration_round_trip_us', 0)
        cpu = creature_results.get('median_cpu_phase_us', 0)

        print()
        print(f"  Creature per-iteration:     {c:.2f} μs")
        print(f"  Traditional per-iteration:  {t:.2f} μs")
        if c > 0:
            print(f"  Speedup:                    {t/c:.2f}x")
        print()
        print(f"  Migration RT:               {mig:.2f} μs (GPU compute + barrier + baton)")
        print(f"  CPU serial phase:           {cpu:.2f} μs")
        print(f"  Launch overhead eliminated:  ~{max(0, t - c):.1f} μs/iter")

    print()
    print("=" * 72)

    # Save
    all_results = {"device": device_name, "N": N, "ground_truth": truth}
    if creature_results:
        all_results["creature_v1"] = creature_results
    if traditional_results:
        all_results["traditional"] = traditional_results

    outpath = args.output or f"nucleus_v1_{device_name.replace(' ', '_')}_N{N}.json"
    with open(outpath, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"  Results saved to: {outpath}")

    # Cleanup fence
    shutil.rmtree(fence_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
