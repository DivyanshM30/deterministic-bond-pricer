# Yubi Fixed-Income Bond Pricing Engine

Production-grade, deterministic, high-throughput bond pricing engine for the **Yubi Engineering Campus Challenge (Problem 1)**.

## Single Run Command

```bash
make run
```

`make run` builds the pinned Docker image (`python:3.12.7-slim-bookworm`, zero runtime network access `--network=none`) and runs:
1. Fast unit & property test suite (`pytest -q -m "not slow"`)
2. Seeded 100,000-bond 5-repeat benchmark (`python -m yubi_bonds.benchmark`)
3. End-to-end sample portfolio valuation (`python -m yubi_bonds.cli --sample`)

## Running Tests

```bash
# Full test suite (including 10,000-bond Decimal-vs-NumPy parity) inside Docker
make test

# Local execution without Docker
PYTHONPATH=src python -m pytest -q
```

## Architecture Flow

```mermaid
flowchart LR
    IN["Portfolio JSON / Term Sheets"] --> VAL["models.py (Pydantic v2 Validation)"]
    CAL["Holiday Calendars"] --> SCH["schedule.py + daycount.py (ISDA/ICMA Schedules)"]
    VAL --> SCH
    SCH --> CTX["pricing_ref.py (ValuationContext)"]
    CRV["Yield Curve Input"] --> BST["curve.py (Bootstrap + Log-Linear DF)"]
    CTX --> REF["Decimal Reference Oracle (pricing_ref.py, solvers.py, risk.py)"]
    BST --> REF
    CTX --> FAST["NumPy Vectorised Batch (pricing_fast.py CSR Arrays)"]
    BST --> FAST
    REF --> OUT["io.py / cli.py (Canonical Sorted JSON / CSV)"]
    FAST --> OUT
    OUT -. "Decoupled Input" .-> EL["elasticity.py (Price-Yield & RFQ Demand OLS)"]
```

## Core Financial Conventions & Assumptions

- **Amortisation & Redemption:** Coupon rates apply to remaining outstanding notional at each period. `redemption_price` (per 100 face) scales the final remaining principal at maturity (`sum(principal_repaid) == face_value` when `redemption_price == 100`).
- **Yield-to-Worst (YTW):** Call/put prices are clean prices per 100 remaining face. `YTW = min(YTM, min(YTCs))`; put yields are reported separately via `yield_to_put` and `put_yields`.
- **Z-Spread & G-Spread:** Z-spread is the constant continuously-compounded spread $z$ added to curve discount factors ($DF(t) \cdot e^{-zt}$) matching dirty market price. G-spread equals `bond_YTM - interpolated_par_yield(T_maturity)`. When the input curve specifies zero rates, benchmark par yields are derived directly from the discount curve matching the bond's compounding convention and frequency.
- **Price Elasticity of Demand (Explicit Separation):** Kept strictly **outside** the core pricing path so valuations remain deterministic and independent of demand estimation:
  - **A. Price-Yield Elasticity (Analytic):** $\varepsilon_{P,y} = \frac{dP/P}{dy/y} = -D_{\text{Mod}} \cdot y$.
  - **B. Demand Elasticity from RFQ Observations $(P, Q)$:** Closed-form OLS for constant-elasticity ($\log Q = a + \varepsilon \log P$ with SE, 95% CI, $R^2$), linear demand ($Q = a - bP$ with point elasticity and revenue-maximising $P^* = a/(2b)$ clipped to a no-arbitrage band), and midpoint arc elasticity.

## CLI & Python API

```bash
# Price sample portfolio
PYTHONPATH=src python -m yubi_bonds.cli --sample

# Price custom portfolio JSON to CSV using fast vectorised engine
PYTHONPATH=src python -m yubi_bonds.cli --input portfolio.json --mode fast --format csv --output results.csv
```

Top-level Python exports are available directly from `yubi_bonds`: `BondTermSheet`, `DiscountCurve`, `PreparedBatch`, `generate_schedule`, `price_from_yield_ref`, `price_batch_fast`, `solve_yield_from_price`, `solve_yield_batch_fast`, `compute_risk`, `solve_call_put_worst`, `price_portfolio`, and `elasticity` functions.
