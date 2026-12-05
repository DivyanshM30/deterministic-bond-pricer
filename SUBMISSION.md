# Submission Header: Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Divyansh Mishra
**Institution & Roll Identifier:** Vellore Institute of Technology (VIT) | 23BCE5071
**GitHub Repository Link:** https://github.com/DivyanshM30/deterministic-bond-pricer
**Target Commit Hash:** <SHA_X> (code frozen here; the submitted head commit only adds this hash)

## 1. Problem Definition
Institutional fixed-income desks need a deterministic, high-throughput bond pricing engine handling heterogeneous term sheets, ISDA day-count rules, holiday schedules, yield curves, embedded options, and demand elasticity without drifting from exact arithmetic.

## 2. Solution Approach with usecase
**Use case:** a desk prices a 100k-bond book overnight and needs auditable, repeatable numbers.
1. Supply a JSON portfolio (term sheets, calendars, curves); invalid bonds are rejected with per-bond reasons.
2. Schedules are compiled once (day counts, business-day rules, stubs, EOM).
3. Choose `--mode fast` (NumPy) or `--mode ref` (Decimal oracle) to get price, accrued, yield, duration, convexity, DV01, spreads, YTC/YTP/YTW.
4. Output is canonical sorted-key JSON/CSV, byte-identical across runs.
5. Optionally run elasticity analysis on RFQ data, separate from pricing.

**Trade-offs:** `Decimal` is exact but ~3,300x slower, so it is the oracle while `float64` NumPy serves production, with parity below `1e-9`. Coupons accrue on remaining notional; `YTW = min(YTM, YTCs)`, puts reported separately. Elasticity (price-yield $-D_{Mod}\cdot y$; log-log, linear, arc demand fits) stays outside the pricer, so valuation never depends on demand data.

## 3. User Interface Design
- **CLI:** `--sample`, or `--input <file> --mode [ref|fast] --format [json|csv] --schedule --output <file>`. In mixed batches, invalid bonds return structured errors while valid ones are still priced.
- **Python API:** pure functions, immutable models (`BondTermSheet`, `PreparedBatch`, `DiscountCurve`, `price_portfolio`).

## 4. System Architecture & Technical Approach
- **Schedules & Day Counts:** backward generation with short/long first/last stubs and EOM preservation; all 7 conventions (30/360 US, 30E/360, 30E/360 ISDA, Act/360, Act/365F, Act/Act ISDA, Act/Act ICMA).
- **Pricing & Solvers:** dirty price $P = \sum_k CF_k \cdot DF_k$ under street, annual, and continuous compounding. Yield, Z-spread, and workout solvers use safeguarded Newton (`rtsafe`: analytic $dP/dy$, bisection fallback, tolerance `1e-12`, cap 120 iterations) and raise `SolverError`, never `NaN`.
- **Curves:** sequential par-yield bootstrapping with log-linear discount-factor interpolation; G-spread uses par yields with matching compounding.
- **Fast Path:** schedules compile into CSR-style flat arrays (`flow_cf`, `flow_p`, `flow_t`, `offsets`) summed via `np.add.reduceat`, avoiding padded-matrix waste.

## 5. Invariants, Concurrency & Edge Conditions
`pytest` + `hypothesis` verify 13 invariants: Decimal-vs-NumPy parity (`< 1e-9`, 10,000 random bonds), yield round-trip, strict price monotonicity, par identity, zero-coupon closed form, accrued bounds, cash-flow sums, ICMA additivity, schedule monotonicity, cross-process SHA-256 determinism, finite-difference duration/convexity, curve repricing, and elasticity recovery. Edge tests: settlement on issue/coupon/maturity/after maturity, yields from `-10%` to `+100%`, 50y monthly bonds, Feb-29 holiday maturities, double stubs, tiny residual amortisation, call-equals-settlement. Structures are immutable and stateless, designed for safe concurrent reads.

## 6. Empirical Benchmarks
GitHub Codespace, 2 vCPU AMD EPYC 7763, Docker `python:3.12.7-slim-bookworm` (`--network=none`), Python 3.12.7, numpy 1.26.4. Five repeats, `seed=42`, 100,000 bonds from 2,000 schedule templates (2,983,050 cash flows); schedules precompiled outside the timed loop. Figures are mean ± std from one `make run` (three runs ranged 833k–960k bonds/s).
- **End to end:** `make run` took 82.0 s from a cold Docker cache (50.7–58.6 s warm) against the 180 s limit.
- **Fast path:** 910,566 ± 28,716 bonds/s (price + risk); 63,996 ± 3,183 bonds/s (yield solver, mean 5.67 iterations, max 12).
- **Decimal reference:** 275.6 ± 13.5 bonds/s (pricing, N=250 slice); 19.2 ± 0.4 bonds/s (yield solver, N=25 slice). Speedup: 3,313x ± 247x.
- **Single-bond latency (µs):** fast p50=68.0, p95=90.7, p99=115.0; reference p50=2,212, p95=12,060, p99=25,365.
- **Memory:** 83.6 MB contiguous arrays (112.7 MB peak traced).

## 7. Trade-Off Analysis & Scalability Limits
**Trade-offs:** float64 speed vs Decimal exactness; CSR saves memory over padded matrices but adds a one-off compile cost; precompiled schedules trade memory for latency. **At 10x (1M bonds, ~30M flows)**, projected by linear extrapolation: arrays reach ~836 MB and single-threaded setup (~29 s context generation plus ~24 s compilation) dominates; `reduceat` is single-threaded. Remediation: shard by template/currency across worker processes, parallelise compilation (`ProcessPoolExecutor`, Cython, or Rust), and stream Arrow/CSV partitions to cap memory.

## 8. AI Assistance Audit Log
**Tools:** Gemini 4 Hydrogen (code generation); Claude for brief drafting and review. I reviewed and ran all output.
Defects found by tests:
1. **Decimal context drift:** returning 34-digit values from `localcontext(prec=34)` caused 1-ULP (`1e-28`) mismatches against 28-digit caller sums; fixed by coercing outputs with the caller's context (`outer_ctx.plus`).
2. **Benchmark harness:** `tracemalloc` over timed loops and uncached context conversion inflated batch setup to 59.4s; fixed by memoising per-context arrays and stopping tracing before timing (2.88s).
3. **Solver stall:** a bracket-width convergence check stalled Newton on convex curves (14.2 avg iterations); switching to `rtsafe` step-size checks gave 5.67.