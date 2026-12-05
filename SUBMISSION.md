# Yubi Engineering Campus Challenge — Problem 1: Deterministic Bond Pricing Engine

- **Candidate Name:** Divyansh Mishra
- **Institution & Roll:** Vellore Institute of Technology (VIT) | 23BCE5071
- **GitHub Link:** `<REPO_URL_PLACEHOLDER>`
- **Target Commit Hash:** `<COMMIT_SHA_PLACEHOLDER>`

## 1. Problem Definition
Institutional fixed-income desks need a deterministic, high-throughput bond pricing engine handling heterogeneous term sheets, ISDA day-count rules, holiday schedules, yield curves, embedded options, and demand elasticity without drifting from exact arithmetic.

## 2. Solution Approach
Users ingest validated JSON portfolios (`BondTermSheet`, calendars, curves), compile schedules once, and route valuation through either an exact `decimal.Decimal` oracle (`pricing_ref.py`) or a vectorised `numpy` fast path (`pricing_fast.py`).
- **Dual-Engine Design:** `Decimal` serves as the zero-drift accounting oracle; `float64` NumPy vectorises batch discounting and root-finding, trading ~`1e-10` numerical slack for >2,500x throughput.
- **Amortisation & YTW:** Coupons accrue on remaining notional; `redemption_price` scales final balance. `YTW = min(YTM, min(YTCs))`, with `YTP` reported separately.
- **Elasticity Separation:** Analytic price-yield elasticity ($\varepsilon_{P,y} = -D_{\text{Mod}} \cdot y$) and RFQ demand models (`log-log`, `linear`, `arc`) sit outside the core pricer so valuation never depends on demand data.

## 3. User Interface Design
- **CLI (`yubi_bonds.cli`):** Supports `--sample` and `--input <file> --mode [ref|fast] --format [json|csv] --schedule --output <file>`. Emits sorted-key canonical JSON or fixed-column CSV; invalid bonds inside mixed batches report structured per-bond errors without halting valid items.
- **Python API (`yubi_bonds`):** Pure functions and immutable dataclasses/Pydantic models (`BondTermSheet`, `PreparedBatch`, `DiscountCurve`, `price_portfolio`).

## 4. System Architecture & Technical Approach
- **Schedules & Day Counts:** Backward/forward schedule generation with `short/long first/last` stubs, EOM preservation, and all 7 ISDA/ICMA conventions (`30/360 US`, `30E/360`, `30E/360 ISDA`, `Act/360`, `Act/365F`, `Act/Act ISDA`, `Act/Act ICMA` with quasi-periods).
- **Pricing & Solvers:** Dirty price $P = \sum_k CF_k \cdot DF_k$ across `street`, `annual`, and `continuous` compounding. Yield, Z-spread, and option workout solvers use safeguarded Newton-Raphson (`rtsafe` with analytic $dP/dy$ and bisection fallback, tolerance `1e-12`, hard cap 120 iterations), raising `SolverError` rather than `NaN`.
- **Curves & Spreads:** Sequential par-yield bootstrapping solved against log-linear discount-factor interpolation ($\ln DF(t)$ linear in $t$). G-spread compares bond YTM against interpolated or zero-derived par yields matching compounding.
- **Fast Path Data Structure:** Heterogeneous schedules compile into CSR-style flat contiguous arrays (`flow_cf`, `flow_p`, `flow_t`, `offsets`) with `np.add.reduceat`, avoiding padded-matrix memory waste (`83.6 MB` for 100k bonds / 2.98M cash flows).

## 5. Invariants, Concurrency & Edge Conditions
Automated `pytest` + `hypothesis` suites verify 13 invariants: Decimal-vs-NumPy parity (`< 1e-9` across 10,000 random bonds), yield round-trip, strict monotonicity, par identity (`clean == 100`), zero-coupon closed form, accrued bounds/continuity, cash-flow sum identity, ICMA additivity, schedule monotonicity, cross-process SHA-256 determinism, finite-difference duration/convexity parity, curve instrument repricing, and synthetic OLS elasticity recovery. Edge tests cover settlement on issue/coupon/maturity/post-maturity, `-10%` to `+100%` yields, 50y monthly bonds, Feb-29 holiday maturities, double stubs, tiny residual amortisation, and call-equals-settlement. All structures are immutable and stateless, making concurrent read-only scaling safe.

## 6. Empirical Benchmarks
Measured on Windows (`Python 3.11.9`, `numpy 1.26.4`, 16-core `Intel64 Family 6 Model 154`) over 5 repeats (`seed=42`, 100,000 bonds from 2,000 diverse schedule templates, 2,983,050 cash flows, schedules precompiled outside pricing loop; Docker `python:3.12.7-slim-bookworm` container numbers to be verified via `make run` in Codespaces):
- **Fast Path Throughput:** `318,377 ± 59,991` bonds/s (price + risk); `27,879 ± 1,044` bonds/s (batch yield solver, mean `5.67` iters, max `12`).
- **Decimal Reference Throughput:** `125.5 ± 13.2` bonds/s (pricing, `N=250` slice); `8.81 ± 0.40` bonds/s (yield solver, `N=25` slice, mean `5.32` iters, max `7`).
- **Speedup:** `2,521x ± 245x` pricing speedup.
- **Single-Bond Latency (µs):** Fast `p50=126.0`, `p95=179.0`, `p99=276.0`; Reference `p50=4,876`, `p95=25,816`, `p99=57,063`.
- **Memory:** `83.57 MB` contiguous arrays (`112.68 MB` peak traced allocation).

## 7. Trade-Off Analysis & Scalability Limits
At 10x scale (1M bonds, ~30M flows), contiguous arrays reach `~836 MB`, `PreparedBatch` compilation (~29s single-threaded) dominates latency, and `np.add.reduceat` runs single-threaded per process. Remediation: (1) shard portfolios across worker processes (`multiprocessing`) keyed by template/currency, (2) parallelize schedule compilation in Rust/Cython or `ProcessPoolExecutor`, and (3) stream CSV/Arrow partitions to bound peak RSS.

## 8. AI Assistance Audit Log
Real defects caught and resolved via automated testing during development:
1. **Decimal Context Drift:** Returning 34-digit `Decimal` values from `localcontext(prec=34)` caused 1-ULP (`1e-28`) mismatches against 28-digit caller sums; fixed by coercing outputs via caller context (`outer_ctx.plus`).
2. **Tracing & Uncached Compilation:** `tracemalloc` over timed loops and uncached context conversion inflated batch setup to 59.4s; fixed by memoizing per-context arrays and stopping `tracemalloc` pre-benchmark (`2.88s` compile).
3. **One-Sided Bracket Bisection:** Checking `(hi - lo)` shrinkage stalled Newton convergence on convex curves (`14.2` avg iters); switched to `rtsafe` step shrinkage (`5.67` avg iters).
4. **1-Day Weekend Stub Collision:** Hypothesis exposed `[Fri, Sat]` back stubs under `PRECEDING` colliding on identical payment dates; retained strict `ScheduleError` guard and filtered degenerate pairs in property generators.
