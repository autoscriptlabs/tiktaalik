#!/usr/bin/env python3
"""
Nucleus v0 — RDPA Proof of Concept: Power Iteration
=====================================================

The creature: a single computational entity that migrates between ARM CPU
and Blackwell GPU through the shared L4 cache on GB10 (DGX Spark).

Architecture:
  - One persistent GPU kernel (pre-compiled with nvcc, loaded via driver API)
  - One CPU thread (the main thread)
  - Both access the same physical memory via cudaMallocManaged (L4 on GB10)
  - A "baton" (single int32 in L4) controls migration
  - The creature's full state lives in managed memory

No CuPy. No NVRTC. No JIT. The kernel is compiled ahead of time with nvcc
and loaded through the CUDA Driver API via ctypes. The creature talks to
the hardware with as little middleware as possible.

Algorithm: Power iteration for dominant eigenvalue.
  - Parallel phase (GPU): matrix-vector multiply  y = A @ x
  - Serial phase (CPU):   normalize y, compute eigenvalue, check convergence

Usage:
  python3 nucleus_v0.py                # default N=512, 100 iterations
  python3 nucleus_v0.py --n 1024       # larger matrix (must be ≤1024 for v0)
  python3 nucleus_v0.py --max-iter 200 # more iterations
  python3 nucleus_v0.py --quick        # fewer iterations for smoke test
"""

import ctypes
import ctypes.util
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
# CUDA Driver API — Thin ctypes Wrappers
# ============================================================================

_libcuda = None
_libcudart = None


def _load_cuda_libs():
    """Load CUDA driver and runtime libraries."""
    global _libcuda, _libcudart

    for path in [
        "libcuda.so.1", "libcuda.so",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
    ]:
        try:
            _libcuda = ctypes.CDLL(path)
            break
        except OSError:
            continue
    if _libcuda is None:
        raise RuntimeError("Cannot find libcuda.so")

    for path in [
        "libcudart.so",
        "/usr/local/cuda/lib64/libcudart.so",
        "/usr/local/cuda-13.0/lib64/libcudart.so",
        "/usr/local/cuda-13/lib64/libcudart.so",
    ]:
        try:
            _libcudart = ctypes.CDLL(path)
            break
        except OSError:
            continue
    if _libcudart is None:
        raise RuntimeError("Cannot find libcudart.so")


def _check_cu(err, msg="CUDA driver error"):
    if err != 0:
        raise RuntimeError(f"{msg}: error code {err}")


def _check_rt(err, msg="CUDA runtime error"):
    if err != 0:
        raise RuntimeError(f"{msg}: cudaError {err}")


# ============================================================================
# Managed Memory
# ============================================================================

_managed_ptrs = []


def managed_alloc(shape, dtype=np.float32):
    """
    Allocate CUDA managed memory. Returns (numpy_array, raw_pointer).
    On GB10, both CPU and GPU access this through L4 at cache speed.
    """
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
        np.dtype(np.float64): ctypes.c_double,
        np.dtype(np.int32):   ctypes.c_int32,
        np.dtype(np.int64):   ctypes.c_int64,
    }
    c_type = ctype_map[dtype]
    buf = (c_type * size).from_address(ptr.value)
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
# Kernel Source
# ============================================================================

CREATURE_GPU_SOURCE = r"""
extern "C" __global__
void creature_gpu_persistent(
    const float* __restrict__ matrix,
    const float* __restrict__ vec_in,
    float* __restrict__ vec_out,
    volatile int* __restrict__ baton,
    const int N
) {
    const int tid = threadIdx.x;

    while (1) {
        // SPIN: wait for migration to GPU
        if (tid == 0) {
            while (baton[0] == 0) {
                // Polling L4 cache line. Nanoseconds on GB10.
            }
        }
        __syncthreads();

        // Death signal
        if (baton[0] == 2) return;

        // GPU PARALLEL PHASE: matrix-vector multiply
        if (tid < N) {
            float sum = 0.0f;
            const float* row = matrix + tid * N;
            for (int j = 0; j < N; j++) {
                sum += row[j] * vec_in[j];
            }
            vec_out[tid] = sum;
        }
        __syncthreads();

        // MIGRATE BACK TO CPU
        if (tid == 0) {
            __threadfence_system();
            baton[0] = 0;
        }
        __syncthreads();
    }
}
"""


# ============================================================================
# Kernel Compilation and Loading
# ============================================================================

def compile_kernel(source, func_name):
    """Compile with nvcc, load via CUDA driver API. No NVRTC."""
    tmpdir = tempfile.mkdtemp(prefix="nucleus_")
    cu_path = os.path.join(tmpdir, "creature.cu")
    cubin_path = os.path.join(tmpdir, "creature.cubin")

    with open(cu_path, 'w') as f:
        f.write(source)

    nvcc = "/usr/local/cuda/bin/nvcc"
    for p in ["/usr/local/cuda-13.0/bin/nvcc", "/usr/local/cuda-13/bin/nvcc"]:
        if not os.path.exists(nvcc) and os.path.exists(p):
            nvcc = p

    # Try architectures in order: sm_120 (Blackwell), sm_100, sm_90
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
            print(f"failed")

    if not compiled:
        print(f"    Last nvcc stderr: {result.stderr[:500]}")
        raise RuntimeError("nvcc compilation failed for all architectures")

    # Initialize driver API
    _check_cu(_libcuda.cuInit(0), "cuInit")

    # Ensure we have a CUDA context
    ctx = ctypes.c_void_p()
    err = _libcuda.cuCtxGetCurrent(ctypes.byref(ctx))
    if err != 0 or ctx.value is None:
        # Force context creation via runtime API
        _check_rt(_libcudart.cudaFree(ctypes.c_void_p(0)), "cudaFree(0) for ctx init")
        _check_cu(_libcuda.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent (retry)")

    # Load module from cubin
    module = ctypes.c_void_p()
    _check_cu(
        _libcuda.cuModuleLoad(ctypes.byref(module), cubin_path.encode('utf-8')),
        "cuModuleLoad"
    )

    # Get function handle
    func = ctypes.c_void_p()
    _check_cu(
        _libcuda.cuModuleGetFunction(ctypes.byref(func), module, func_name.encode('utf-8')),
        "cuModuleGetFunction"
    )

    print(f"    Kernel loaded: {func_name}")
    return func, module, tmpdir


def launch_kernel(func, args_ptrs, grid, block, stream=None):
    """Launch kernel via cuLaunchKernel."""
    n = len(args_ptrs)
    ParamsArray = ctypes.c_void_p * n
    params = ParamsArray(*[ctypes.cast(ctypes.pointer(p), ctypes.c_void_p) for p in args_ptrs])

    gx = grid[0] if len(grid) > 0 else 1
    gy = grid[1] if len(grid) > 1 else 1
    gz = grid[2] if len(grid) > 2 else 1
    bx = block[0] if len(block) > 0 else 1
    by = block[1] if len(block) > 1 else 1
    bz = block[2] if len(block) > 2 else 1

    _check_cu(
        _libcuda.cuLaunchKernel(
            func,
            gx, gy, gz,
            bx, by, bz,
            0,  # shared mem
            stream if stream else ctypes.c_void_p(0),
            params,
            ctypes.c_void_p(0),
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
# Run: Creature (RDPA Migration)
# ============================================================================

def run_creature(N, max_iter, tol, verbose=True):
    if N > 1024:
        raise ValueError(f"N={N} exceeds 1024 threads per block")

    # Allocate creature body in managed memory
    mat_cpu, mat_ptr = managed_alloc((N, N), np.float32)
    vin_cpu, vin_ptr = managed_alloc(N, np.float32)
    vout_cpu, vout_ptr = managed_alloc(N, np.float32)
    _, baton_ptr = managed_alloc(1, np.int32)

    # Volatile baton access
    baton = ctypes.cast(baton_ptr, ctypes.POINTER(ctypes.c_int32))

    # Initialize state
    rng = np.random.RandomState(42)
    A = rng.randn(N, N).astype(np.float32)
    A = (A + A.T) / 2.0
    mat_cpu[:] = A

    x0 = rng.randn(N).astype(np.float32)
    x0 /= np.linalg.norm(x0)
    vin_cpu[:] = x0

    baton[0] = 0
    sync_device()

    # Compile and load
    func, module, tmpdir = compile_kernel(CREATURE_GPU_SOURCE, 'creature_gpu_persistent')

    # Kernel arguments
    arg_mat = ctypes.c_void_p(mat_ptr)
    arg_vin = ctypes.c_void_p(vin_ptr)
    arg_vout = ctypes.c_void_p(vout_ptr)
    arg_baton = ctypes.c_void_p(baton_ptr)
    arg_N = ctypes.c_int(N)

    # Birth: launch persistent kernel
    stream = create_stream()
    launch_kernel(
        func,
        [arg_mat, arg_vin, arg_vout, arg_baton, arg_N],
        grid=(1,), block=(N,),
        stream=stream,
    )
    print(f"    Creature born. Persistent kernel spinning on L4 baton.")
    time.sleep(0.01)  # let GPU kernel reach spin loop

    # Lifecycle
    eigenvalue = 0.0
    converged = False
    migration_ns = []
    cpu_phase_ns = []
    iteration_ns = []

    t_life_start = time.perf_counter_ns()

    for i in range(max_iter):
        t_iter_start = time.perf_counter_ns()

        # MIGRATE TO GPU
        t_mig = time.perf_counter_ns()
        baton[0] = 1

        while baton[0] != 0:
            pass
        t_mig_done = time.perf_counter_ns()
        migration_ns.append(t_mig_done - t_mig)

        # CPU SERIAL PHASE
        t_cpu = time.perf_counter_ns()

        norm = np.linalg.norm(vout_cpu)
        if norm > 0:
            vout_cpu[:] = vout_cpu / norm

        new_eigenvalue = float(np.dot(vout_cpu, vin_cpu))
        residual = abs(new_eigenvalue - eigenvalue)
        eigenvalue = new_eigenvalue
        vin_cpu[:] = vout_cpu[:]

        t_cpu_done = time.perf_counter_ns()
        cpu_phase_ns.append(t_cpu_done - t_cpu)

        t_iter_end = time.perf_counter_ns()
        iteration_ns.append(t_iter_end - t_iter_start)

        if residual < tol and i > 0:
            converged = True
            break

    # Death
    baton[0] = 2
    sync_stream(stream)
    t_life_end = time.perf_counter_ns()
    n_iters = i + 1

    shutil.rmtree(tmpdir, ignore_errors=True)

    def median(xs):
        s = sorted(xs)
        return s[len(s) // 2] if s else 0

    results = {
        "method": "creature_rdpa",
        "N": N,
        "matrix_bytes": N * N * 4,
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
        print(f"\n  Creature (RDPA):")
        print(f"    Eigenvalue:       {eigenvalue:.8f}")
        print(f"    Iterations:       {n_iters} ({'converged' if converged else 'max reached'})")
        print(f"    Total life:       {results['total_life_us']:.1f} μs")
        print(f"    Per iteration:    {results['median_iteration_us']:.2f} μs (median)")
        print(f"    Migration RT:     {results['median_migration_round_trip_us']:.2f} μs (median)")
        print(f"    CPU phase:        {results['median_cpu_phase_us']:.2f} μs (median)")
        if results['p5_migration_us'] is not None:
            print(f"    Migration p5/p95: {results['p5_migration_us']:.2f} / {results['p95_migration_us']:.2f} μs")
        print(f"    Migration min:    {results['min_migration_us']:.2f} μs")
        print(f"    Migration max:    {results['max_migration_us']:.2f} μs")

    return results


# ============================================================================
# Run: Traditional (Launch Per Iteration)
# ============================================================================

def run_traditional(N, max_iter, tol, verbose=True):
    """Standard approach: new kernel launch every iteration via PyTorch."""
    try:
        import torch
    except ImportError:
        print("  PyTorch not available — skipping traditional comparison.")
        return None

    if not torch.cuda.is_available():
        print("  CUDA not available in PyTorch — skipping.")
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
    t_life_start = time.perf_counter_ns()

    for i in range(max_iter):
        t_iter = time.perf_counter_ns()

        y = A @ x
        torch.cuda.synchronize()

        norm_val = torch.linalg.norm(y).item()
        if norm_val > 0:
            y = y / norm_val

        new_eigenvalue = float(torch.dot(y, x).item())
        torch.cuda.synchronize()

        residual = abs(new_eigenvalue - eigenvalue)
        eigenvalue = new_eigenvalue
        x = y.clone()

        torch.cuda.synchronize()
        t_iter_end = time.perf_counter_ns()
        iteration_ns.append(t_iter_end - t_iter)

        if residual < tol and i > 0:
            converged = True
            break

    t_life_end = time.perf_counter_ns()
    n_iters = i + 1

    def median(xs):
        s = sorted(xs)
        return s[len(s) // 2] if s else 0

    results = {
        "method": "traditional_launch",
        "N": N,
        "matrix_bytes": N * N * 4,
        "iterations": n_iters,
        "converged": converged,
        "eigenvalue": eigenvalue,
        "residual": residual,
        "total_life_us": (t_life_end - t_life_start) / 1000,
        "median_iteration_us": median(iteration_ns) / 1000,
    }

    if verbose:
        print(f"\n  Traditional (launch-per-iter, PyTorch):")
        print(f"    Eigenvalue:       {eigenvalue:.8f}")
        print(f"    Iterations:       {n_iters} ({'converged' if converged else 'max reached'})")
        print(f"    Total life:       {results['total_life_us']:.1f} μs")
        print(f"    Per iteration:    {results['median_iteration_us']:.2f} μs (median)")

    return results


# ============================================================================
# Validation & Utilities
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
    parser = argparse.ArgumentParser(description="Nucleus v0 — RDPA PoC: Power Iteration")
    parser.add_argument("--n", type=int, default=512, help="Matrix dimension (max 1024)")
    parser.add_argument("--max-iter", type=int, default=100, help="Max iterations")
    parser.add_argument("--tol", type=float, default=1e-7, help="Convergence tolerance")
    parser.add_argument("--quick", action="store_true", help="Smoke test (N=128, 20 iters)")
    parser.add_argument("--output", "-o", type=str, default=None, help="JSON output path")
    parser.add_argument("--skip-traditional", action="store_true", help="Skip comparison")
    args = parser.parse_args()

    if args.quick:
        args.n = 128
        args.max_iter = 20

    N = args.n
    if N > 1024:
        print(f"ERROR: N={N} > 1024 (single block limit in v0).")
        sys.exit(1)

    _load_cuda_libs()

    device_name = get_device_name()
    mem_free, mem_total = get_device_memory()
    matrix_bytes = N * N * 4
    creature_bytes = matrix_bytes + N * 4 * 2 + 4

    print("=" * 72)
    print("  NUCLEUS v0 — RDPA Proof of Concept: Power Iteration")
    print("=" * 72)
    print(f"  Device:          {device_name}")
    if mem_total > 0:
        print(f"  Memory:          {mem_free/1e9:.1f} / {mem_total/1e9:.1f} GB")
    print(f"  Matrix:          {N}×{N} float32 ({matrix_bytes:,} bytes)")
    print(f"  Creature body:   {creature_bytes:,} bytes")
    print(f"  L4 cache:        16,777,216 bytes")
    print(f"  Fits in L4:      {'YES' if creature_bytes <= 16_777_216 else 'NO — spills'}")
    print(f"  Max iterations:  {args.max_iter}")
    print(f"  Tolerance:       {args.tol}")
    print("=" * 72)
    print()

    print("▸ Ground truth (numpy eigvalsh)...")
    truth = validate_eigenvalue(N)
    print(f"  Dominant eigenvalue: {truth:.8f}")
    print()

    print("▸ Running creature (RDPA migration)...")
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

    traditional_results = None
    if not args.skip_traditional:
        print("▸ Running traditional (launch-per-iteration, PyTorch)...")
        try:
            traditional_results = run_traditional(N, args.max_iter, args.tol)
        except Exception as e:
            print(f"  FAILED: {e}")

    print()
    print("=" * 72)
    print("  RESULTS")
    print("=" * 72)

    if creature_results:
        err = abs(creature_results['eigenvalue'] - truth) / max(abs(truth), 1e-30)
        print(f"  Creature eigenvalue error:  {err:.2e}")

    if traditional_results:
        err = abs(traditional_results['eigenvalue'] - truth) / max(abs(truth), 1e-30)
        print(f"  Traditional eigenvalue err: {err:.2e}")

    if creature_results and traditional_results:
        c = creature_results['median_iteration_us']
        t = traditional_results['median_iteration_us']
        print()
        print(f"  Creature per-iteration:     {c:.2f} μs")
        print(f"  Traditional per-iteration:  {t:.2f} μs")
        print(f"  Speedup:                    {t/c:.2f}x" if c > 0 else "  Speedup: ∞")
        print()
        mig = creature_results.get('median_migration_round_trip_us', 0)
        cpu = creature_results.get('median_cpu_phase_us', 0)
        print(f"  Migration RT (med):         {mig:.2f} μs (includes GPU compute)")
        print(f"  CPU serial phase (med):     {cpu:.2f} μs")
        print(f"  Implied GPU compute:        ~{max(0, mig):.1f} μs")
        print(f"  Implied migration overhead: ~{max(0, c - cpu - (t - cpu)):.1f} μs")

    print()
    print("=" * 72)

    all_results = {"device": device_name, "N": N, "ground_truth": truth}
    if creature_results:
        all_results["creature"] = creature_results
    if traditional_results:
        all_results["traditional"] = traditional_results

    outpath = args.output or f"nucleus_v0_{device_name.replace(' ', '_')}_N{N}.json"
    with open(outpath, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"  Results saved to: {outpath}")


if __name__ == "__main__":
    main()
