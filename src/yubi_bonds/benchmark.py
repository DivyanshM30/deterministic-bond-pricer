"""Statistical benchmark harness comparing Decimal reference vs NumPy fast path."""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
from decimal import Decimal
from pathlib import Path

import numpy as np

from yubi_bonds.models import CompoundingConvention
from yubi_bonds.pricing_fast import (
    PreparedBatch,
    price_batch_fast,
    solve_yield_batch_fast,
)
from yubi_bonds.pricing_ref import price_and_derivatives_from_context
from yubi_bonds.sample_data import build_diverse_contexts
from yubi_bonds.solvers import solve_yield_from_context


def _detect_cpu_model() -> str:
    proc_cpuinfo = Path("/proc/cpuinfo")
    if proc_cpuinfo.exists():
        try:
            for line in proc_cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    proc = platform.processor()
    if proc:
        return proc
    return platform.machine() or "unknown"


def _mean_std(vals: list[float]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(vals), 4),
        "std": round(statistics.stdev(vals) if len(vals) > 1 else 0.0, 4),
    }


def run_benchmark(
    *,
    n_bonds: int = 100_000,
    unique_templates: int = 2_000,
    n_ref_bonds: int = 250,
    n_ref_solver: int = 25,
    n_latency_samples: int = 250,
    repeats: int = 5,
    seed: int = 42,
) -> dict:
    """Run the reproducible multi-run benchmark and return structured metrics."""
    t_gen0 = time.perf_counter()
    ctxs, yields_np = build_diverse_contexts(
        n_bonds, seed=seed, unique_templates=unique_templates
    )
    t_gen1 = time.perf_counter()

    tracemalloc.start()
    batch = PreparedBatch.from_contexts(ctxs)
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    t_compile = time.perf_counter()

    # Pre-compile 1-bond batches for single-bond fast latency measurement
    single_batches = [PreparedBatch.from_contexts([ctxs[i]]) for i in range(n_latency_samples)]
    single_y_np = [np.array([yields_np[i]], dtype=np.float64) for i in range(n_latency_samples)]

    ref_ctxs = ctxs[:n_ref_bonds]
    ref_yields = [Decimal(str(yields_np[i])) for i in range(n_ref_bonds)]

    # Warmup pass (excluded from timed repeats)
    warm_res = price_batch_fast(batch, yields_np, CompoundingConvention.STREET, compute_risk=True)
    _ = solve_yield_batch_fast(batch, warm_res.clean_price, is_clean=True)

    fast_price_tp: list[float] = []
    fast_solve_tp: list[float] = []
    ref_price_tp: list[float] = []
    ref_solve_tp: list[float] = []
    speedups: list[float] = []

    ref_lat_p50: list[float] = []
    ref_lat_p95: list[float] = []
    ref_lat_p99: list[float] = []
    fast_lat_p50: list[float] = []
    fast_lat_p95: list[float] = []
    fast_lat_p99: list[float] = []

    last_fast_iters = None
    last_ref_iters: list[int] = []

    for _ in range(repeats):
        # 1. Fast batch price + risk (100k bonds)
        t0 = time.perf_counter()
        fast_p = price_batch_fast(batch, yields_np, CompoundingConvention.STREET, compute_risk=True)
        t1 = time.perf_counter()
        fast_price_tp.append(n_bonds / (t1 - t0))

        # 2. Fast batch yield solver (100k bonds)
        t2 = time.perf_counter()
        fast_sy = solve_yield_batch_fast(batch, fast_p.clean_price, is_clean=True)
        t3 = time.perf_counter()
        fast_solve_tp.append(n_bonds / (t3 - t2))
        last_fast_iters = fast_sy.iterations

        # 3. Reference Decimal batch pricing + single-bond latency
        ref_lats_us: list[float] = []
        ref_clean_targets: list[Decimal] = []
        t4 = time.perf_counter()
        for idx, (rctx, ry) in enumerate(zip(ref_ctxs, ref_yields)):
            ts = time.perf_counter()
            dirty_d, _, _ = price_and_derivatives_from_context(
                rctx, ry, CompoundingConvention.STREET
            )
            te = time.perf_counter()
            if idx < n_latency_samples:
                ref_lats_us.append((te - ts) * 1e6)
            ref_clean_targets.append(dirty_d - rctx.accrued_per_100)
        t5 = time.perf_counter()
        ref_tp = n_ref_bonds / (t5 - t4)
        ref_price_tp.append(ref_tp)
        speedups.append(fast_price_tp[-1] / ref_tp)

        # 4. Reference Decimal yield solver on subset
        iter_counts: list[int] = []
        t6 = time.perf_counter()
        for rctx, tc in zip(ref_ctxs[:n_ref_solver], ref_clean_targets[:n_ref_solver]):
            sres = solve_yield_from_context(rctx, tc, price_type="clean")
            iter_counts.append(sres.iterations)
        t7 = time.perf_counter()
        ref_solve_tp.append(n_ref_solver / (t7 - t6))
        last_ref_iters = iter_counts

        # 5. Fast single-bond latency
        fast_lats_us: list[float] = []
        for sb, sy in zip(single_batches, single_y_np):
            ts = time.perf_counter()
            _ = price_batch_fast(sb, sy, CompoundingConvention.STREET, compute_risk=True)
            te = time.perf_counter()
            fast_lats_us.append((te - ts) * 1e6)

        ref_lats_arr = np.array(ref_lats_us, dtype=np.float64)
        fast_lats_arr = np.array(fast_lats_us, dtype=np.float64)
        ref_lat_p50.append(float(np.percentile(ref_lats_arr, 50)))
        ref_lat_p95.append(float(np.percentile(ref_lats_arr, 95)))
        ref_lat_p99.append(float(np.percentile(ref_lats_arr, 99)))
        fast_lat_p50.append(float(np.percentile(fast_lats_arr, 50)))
        fast_lat_p95.append(float(np.percentile(fast_lats_arr, 95)))
        fast_lat_p99.append(float(np.percentile(fast_lats_arr, 99)))

    batch_array_bytes = (
        batch.accrued.nbytes
        + batch.comp_freq.nbytes
        + batch.is_at_maturity.nbytes
        + batch.maturity_redemption.nbytes
        + batch.offsets.nbytes
        + batch.flow_bond_idx.nbytes
        + batch.flow_cf.nbytes
        + batch.flow_p.nbytes
        + batch.flow_t.nbytes
        + batch.initial_guesses.nbytes
    )

    assert last_fast_iters is not None
    fast_iter_stats = {
        "mean": round(float(np.mean(last_fast_iters)), 3),
        "p50": float(np.percentile(last_fast_iters, 50)),
        "p95": float(np.percentile(last_fast_iters, 95)),
        "p99": float(np.percentile(last_fast_iters, 99)),
        "max": int(np.max(last_fast_iters)),
    }
    ref_iter_arr = np.array(last_ref_iters, dtype=np.float64)
    ref_iter_stats = {
        "mean": round(float(np.mean(ref_iter_arr)), 3),
        "p50": float(np.percentile(ref_iter_arr, 50)),
        "p95": float(np.percentile(ref_iter_arr, 95)),
        "p99": float(np.percentile(ref_iter_arr, 99)),
        "max": int(np.max(ref_iter_arr)),
    }

    return {
        "environment": {
            "cpu_model": _detect_cpu_model(),
            "cpu_count_logical": os.cpu_count(),
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "architecture": platform.machine(),
        },
        "baseline_assumptions": {
            "portfolio_size": n_bonds,
            "unique_schedule_templates": unique_templates,
            "total_cash_flows_in_batch": int(batch.flow_cf.shape[0]),
            "ref_slice_size_pricing": n_ref_bonds,
            "ref_slice_size_solver": n_ref_solver,
            "single_bond_latency_samples": n_latency_samples,
            "repeats": repeats,
            "seed": seed,
            "compounding": "street",
            "schedules_precomputed_outside_pricing_loop": True,
        },
        "setup_timing_s": {
            "generate_contexts_s": round(t_gen1 - t_gen0, 3),
            "compile_prepared_batch_s": round(t_compile - t_gen1, 3),
        },
        "throughput_bonds_per_sec": {
            "fast_price_and_risk": _mean_std(fast_price_tp),
            "fast_yield_solver": _mean_std(fast_solve_tp),
            "ref_price": _mean_std(ref_price_tp),
            "ref_yield_solver": _mean_std(ref_solve_tp),
            "pricing_speedup_x": _mean_std(speedups),
        },
        "single_bond_latency_us": {
            "ref_p50": _mean_std(ref_lat_p50),
            "ref_p95": _mean_std(ref_lat_p95),
            "ref_p99": _mean_std(ref_lat_p99),
            "fast_p50": _mean_std(fast_lat_p50),
            "fast_p95": _mean_std(fast_lat_p95),
            "fast_p99": _mean_std(fast_lat_p99),
        },
        "solver_iterations": {
            "fast_batch_100k": fast_iter_stats,
            "ref_decimal_slice": ref_iter_stats,
        },
        "memory_mb": {
            "prepared_batch_arrays_mb": round(batch_array_bytes / (1024 * 1024), 3),
            "tracemalloc_current_mb": round(current_mem / (1024 * 1024), 3),
            "tracemalloc_peak_mb": round(peak_mem / (1024 * 1024), 3),
        },
    }


def main() -> int:
    """Run benchmark and print canonical JSON report."""
    report = run_benchmark()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
