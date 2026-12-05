"""Portfolio JSON/CSV ingestion, batch orchestration, and canonical deterministic output."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError as PydanticValidationError

from yubi_bonds.calendars import CalendarRegistry
from yubi_bonds.curve import (
    DiscountCurve,
    compute_g_spread,
    price_from_curve,
    solve_z_spread,
)
from yubi_bonds.elasticity import price_yield_elasticity
from yubi_bonds.errors import ValidationError, YubiBondError
from yubi_bonds.models import PortfolioBondItem, PortfolioRequest, RoundingConfig
from yubi_bonds.pricing_fast import PreparedBatch, price_batch_fast, solve_yield_batch_fast
from yubi_bonds.pricing_ref import (
    ValuationContext,
    build_valuation_context,
    price_and_derivatives_from_context,
    round_price,
)
from yubi_bonds.risk import compute_risk_from_context
from yubi_bonds.solvers import solve_call_put_worst, solve_yield_from_context


def _extract_raw_isin(raw_item: Any, idx: int) -> str:
    if isinstance(raw_item, dict):
        ts = raw_item.get("term_sheet")
        if isinstance(ts, dict):
            val = ts.get("isin") or ts.get("id")
            if isinstance(val, str) and val.strip():
                return val.strip()
        val2 = raw_item.get("isin") or raw_item.get("id")
        if isinstance(val2, str) and val2.strip():
            return val2.strip()
    return f"INDEX_{idx}"


def _format_dec(val: Decimal | float | None, decimals: int = 8) -> str | None:
    if val is None:
        return None
    if isinstance(val, float):
        return f"{val:.{decimals}f}"
    return str(val)


def _price_single_item_ref(
    item: PortfolioBondItem,
    vctx: ValuationContext,
    cal_reg: CalendarRegistry,
    curves: dict[str, DiscountCurve],
    rounding: RoundingConfig,
    include_schedule: bool,
) -> dict[str, Any]:
    bond = item.term_sheet
    cal = cal_reg.get(bond.calendar_name)

    yield_rate = item.yield_rate
    if yield_rate is None and item.market_price is not None:
        solved = solve_yield_from_context(
            vctx,
            item.market_price,
            price_type=item.price_type,
            compounding=item.compounding,
        )
        yield_rate = solved.yield_rate

    curve_clean: Decimal | None = None
    curve_dirty: Decimal | None = None
    z_spread: Decimal | None = None
    g_spread: Decimal | None = None

    curve: DiscountCurve | None = None
    if item.curve_name is not None:
        curve = curves.get(item.curve_name)
        if curve is None:
            raise ValidationError(
                f"Unknown curve '{item.curve_name}'",
                details={"curve_name": item.curve_name, "available": sorted(curves.keys())},
            )
        curve_clean, curve_dirty = price_from_curve(vctx, curve)
        if yield_rate is None and item.market_price is None and not vctx.is_at_maturity:
            yield_rate = solve_yield_from_context(
                vctx,
                curve_clean,
                price_type="clean",
                compounding=item.compounding,
            ).yield_rate

    if yield_rate is not None:
        un_dirty, _, _ = price_and_derivatives_from_context(vctx, yield_rate, item.compounding)
        un_acc = vctx.accrued_per_100
        un_clean = un_dirty - un_acc
        rm = compute_risk_from_context(vctx, yield_rate, item.compounding)
        py_elast = price_yield_elasticity(rm.modified_duration, yield_rate)
    elif vctx.is_at_maturity:
        un_dirty = vctx.at_maturity_redemption_per_100
        un_acc = Decimal("0")
        un_clean = un_dirty
        rm = compute_risk_from_context(vctx, Decimal("0"), item.compounding)
        py_elast = 0.0
    else:
        raise ValidationError(
            "Bond item must specify `yield_rate`, `market_price`, or `curve_name`"
        )

    if curve is not None and not vctx.is_at_maturity:
        target_for_spread = item.market_price if item.market_price is not None else un_clean
        pt_type = item.price_type if item.market_price is not None else "clean"
        z_spread = solve_z_spread(vctx, curve, target_for_spread, price_type=pt_type)
        if yield_rate is not None:
            g_spread = compute_g_spread(vctx, curve, yield_rate, compounding=item.compounding)

    ytc = None
    ytp = None
    ytw = None
    worst_date = None
    if (bond.call_schedule or bond.put_schedule) and not vctx.is_at_maturity:
        opt_target = item.market_price if item.market_price is not None else un_clean
        opt_type = item.price_type if item.market_price is not None else "clean"
        opt_res = solve_call_put_worst(
            bond,
            cal,
            vctx.settlement_date,
            opt_target,
            price_type=opt_type,
            compounding=item.compounding,
            settlement_date=vctx.settlement_date,
            schedule=vctx.schedule,
        )
        ytc = opt_res.yield_to_call
        ytp = opt_res.yield_to_put
        ytw = opt_res.yield_to_worst
        worst_date = opt_res.worst_date.isoformat()

    record: dict[str, Any] = {
        "isin": bond.isin,
        "status": "ok",
        "currency": bond.currency,
        "settlement_date": vctx.settlement_date.isoformat(),
        "compounding": item.compounding.value,
        "clean_price": str(round_price(un_clean, rounding)),
        "dirty_price": str(round_price(un_dirty, rounding)),
        "accrued_interest": str(round_price(un_acc, rounding)),
        "yield_to_maturity": str(round(yield_rate, 10)) if yield_rate is not None else None,
        "macaulay_duration": str(round(rm.macaulay_duration, 8)),
        "modified_duration": str(round(rm.modified_duration, 8)),
        "convexity": str(round(rm.convexity, 8)),
        "dv01": str(round(rm.dv01, 8)),
        "price_yield_elasticity": round(py_elast, 8),
        "curve_clean_price": str(round_price(curve_clean, rounding)) if curve_clean is not None else None,
        "curve_dirty_price": str(round_price(curve_dirty, rounding)) if curve_dirty is not None else None,
        "z_spread": str(round(z_spread, 10)) if z_spread is not None else None,
        "g_spread": str(round(g_spread, 10)) if g_spread is not None else None,
        "yield_to_call": str(round(ytc, 10)) if ytc is not None else None,
        "yield_to_put": str(round(ytp, 10)) if ytp is not None else None,
        "yield_to_worst": str(round(ytw, 10)) if ytw is not None else None,
        "worst_workout_date": worst_date,
    }
    if include_schedule:
        record["cash_flows"] = [
            {
                "period_index": row.period_index,
                "accrual_start": row.accrual_start.isoformat(),
                "accrual_end": row.accrual_end.isoformat(),
                "payment_date": row.payment_date.isoformat(),
                "year_fraction": str(round(row.year_fraction, 10)),
                "coupon_rate": str(row.coupon_rate),
                "notional_start": str(row.notional_start),
                "coupon_amount": str(round_price(row.coupon_amount, rounding)),
                "principal_amount": str(round_price(row.principal_amount, rounding)),
                "total_cash_flow": str(round_price(row.total_cash_flow, rounding)),
            }
            for row in vctx.schedule.periods
        ]
    return record


def price_portfolio(
    raw_portfolio: dict[str, Any],
    *,
    mode: Literal["ref", "fast"] = "ref",
    include_schedule: bool = False,
) -> dict[str, Any]:
    """Validate and price a portfolio dict deterministically, isolating per-bond errors."""
    try:
        req = PortfolioRequest.model_validate(raw_portfolio)
    except PydanticValidationError as exc:
        raise ValidationError(
            "Invalid top-level portfolio payload",
            details={"errors": exc.errors()},
        ) from exc

    cal_reg = CalendarRegistry.from_dict(
        {k: [d.isoformat() for d in v] for k, v in req.calendars.items()}
    )
    curves: dict[str, DiscountCurve] = {}
    for cin in req.curves:
        curves[cin.name] = DiscountCurve.from_input(cin)

    results: list[dict[str, Any] | None] = [None] * len(req.bonds)
    valid_items: list[tuple[int, PortfolioBondItem, ValuationContext]] = []
    errors: list[dict[str, Any]] = []

    for idx, raw_item in enumerate(req.bonds):
        raw_isin = _extract_raw_isin(raw_item, idx)
        try:
            item = PortfolioBondItem.model_validate(raw_item)
            cal = cal_reg.get(item.term_sheet.calendar_name)
            vctx = build_valuation_context(item.term_sheet, cal, req.valuation_date)
            valid_items.append((idx, item, vctx))
        except PydanticValidationError as exc:
            err_entry = {
                "index": idx,
                "isin": raw_isin,
                "status": "error",
                "error_code": "VALIDATION_ERROR",
                "message": "Term-sheet validation failed",
                "details": [
                    {"loc": ".".join(str(x) for x in e["loc"]), "msg": e["msg"]}
                    for e in exc.errors()
                ],
            }
            results[idx] = err_entry
            errors.append(err_entry)
        except YubiBondError as exc:
            err_entry = {
                "index": idx,
                "isin": raw_isin,
                "status": "error",
                **exc.to_dict(),
            }
            results[idx] = err_entry
            errors.append(err_entry)

    if mode == "fast" and valid_items:
        # Fast vectorised batch path for homogeneous yield/price batches
        # Group by compounding convention while preserving deterministic index placement
        for comp_val in sorted({it.compounding.value for _, it, _ in valid_items}):
            sub = [(i, it, vc) for i, it, vc in valid_items if it.compounding.value == comp_val]
            # Split yield-given vs market_price-given
            y_sub = [(i, it, vc) for i, it, vc in sub if it.yield_rate is not None]
            p_sub = [(i, it, vc) for i, it, vc in sub if it.yield_rate is None and it.market_price is not None]
            other_sub = [(i, it, vc) for i, it, vc in sub if it.yield_rate is None and it.market_price is None]

            if y_sub:
                import numpy as np

                batch = PreparedBatch.from_contexts([vc for _, _, vc in y_sub])
                y_arr = np.array([float(it.yield_rate) for _, it, _ in y_sub], dtype=np.float64)
                fres = price_batch_fast(batch, y_arr, y_sub[0][1].compounding, compute_risk=True)
                for k, (idx, item, vctx) in enumerate(y_sub):
                    q_clean = round_price(Decimal(str(fres.clean_price[k])), req.rounding)
                    q_dirty = round_price(Decimal(str(fres.dirty_price[k])), req.rounding)
                    q_acc = round_price(Decimal(str(fres.accrued_interest[k])), req.rounding)
                    mod_d = float(fres.modified_duration[k])
                    yv = float(y_arr[k])
                    results[idx] = {
                        "isin": item.term_sheet.isin,
                        "status": "ok",
                        "currency": item.term_sheet.currency,
                        "settlement_date": vctx.settlement_date.isoformat(),
                        "compounding": item.compounding.value,
                        "clean_price": str(q_clean),
                        "dirty_price": str(q_dirty),
                        "accrued_interest": str(q_acc),
                        "yield_to_maturity": str(item.yield_rate),
                        "macaulay_duration": f"{float(fres.macaulay_duration[k]):.8f}",
                        "modified_duration": f"{mod_d:.8f}",
                        "convexity": f"{float(fres.convexity[k]):.8f}",
                        "dv01": f"{float(fres.dv01[k]):.8f}",
                        "price_yield_elasticity": round(price_yield_elasticity(mod_d, yv), 8),
                        "curve_clean_price": None,
                        "curve_dirty_price": None,
                        "z_spread": None,
                        "g_spread": None,
                        "yield_to_call": None,
                        "yield_to_put": None,
                        "yield_to_worst": None,
                        "worst_workout_date": None,
                    }

            if p_sub:
                import numpy as np

                batch = PreparedBatch.from_contexts([vc for _, _, vc in p_sub])
                p_arr = np.array([float(it.market_price) for _, it, _ in p_sub], dtype=np.float64)
                clean_mask = all(it.price_type == "clean" for _, it, _ in p_sub)
                if clean_mask:
                    sres = solve_yield_batch_fast(batch, p_arr, is_clean=True, compounding=p_sub[0][1].compounding)
                    fres = price_batch_fast(batch, sres.yield_rate, p_sub[0][1].compounding, compute_risk=True)
                    for k, (idx, item, vctx) in enumerate(p_sub):
                        if not sres.converged[k]:
                            err_entry = {
                                "index": idx,
                                "isin": item.term_sheet.isin,
                                "status": "error",
                                "error_code": "SOLVER_ERROR",
                                "message": "Fast batch yield solver did not converge",
                            }
                            results[idx] = err_entry
                            errors.append(err_entry)
                            continue
                        yv = float(sres.yield_rate[k])
                        mod_d = float(fres.modified_duration[k])
                        results[idx] = {
                            "isin": item.term_sheet.isin,
                            "status": "ok",
                            "currency": item.term_sheet.currency,
                            "settlement_date": vctx.settlement_date.isoformat(),
                            "compounding": item.compounding.value,
                            "clean_price": str(round_price(Decimal(str(fres.clean_price[k])), req.rounding)),
                            "dirty_price": str(round_price(Decimal(str(fres.dirty_price[k])), req.rounding)),
                            "accrued_interest": str(round_price(Decimal(str(fres.accrued_interest[k])), req.rounding)),
                            "yield_to_maturity": f"{yv:.10f}",
                            "macaulay_duration": f"{float(fres.macaulay_duration[k]):.8f}",
                            "modified_duration": f"{mod_d:.8f}",
                            "convexity": f"{float(fres.convexity[k]):.8f}",
                            "dv01": f"{float(fres.dv01[k]):.8f}",
                            "price_yield_elasticity": round(price_yield_elasticity(mod_d, yv), 8),
                            "curve_clean_price": None,
                            "curve_dirty_price": None,
                            "z_spread": None,
                            "g_spread": None,
                            "yield_to_call": None,
                            "yield_to_put": None,
                            "yield_to_worst": None,
                            "worst_workout_date": None,
                        }
                else:
                    other_sub.extend(p_sub)

            for idx, item, vctx in other_sub:
                try:
                    results[idx] = _price_single_item_ref(
                        item, vctx, cal_reg, curves, req.rounding, include_schedule
                    )
                except YubiBondError as exc:
                    err_entry = {"index": idx, "isin": item.term_sheet.isin, "status": "error", **exc.to_dict()}
                    results[idx] = err_entry
                    errors.append(err_entry)
    else:
        for idx, item, vctx in valid_items:
            try:
                results[idx] = _price_single_item_ref(
                    item, vctx, cal_reg, curves, req.rounding, include_schedule
                )
            except YubiBondError as exc:
                err_entry = {
                    "index": idx,
                    "isin": item.term_sheet.isin,
                    "status": "error",
                    **exc.to_dict(),
                }
                results[idx] = err_entry
                errors.append(err_entry)

    final_results = [r for r in results if r is not None]
    return {
        "valuation_date": req.valuation_date.isoformat(),
        "mode": mode,
        "total_bonds": len(req.bonds),
        "priced_count": len(req.bonds) - len(errors),
        "error_count": len(errors),
        "results": final_results,
        "errors": errors,
    }


def to_canonical_json(payload: dict[str, Any]) -> str:
    """Serialize payload to deterministic sorted-key JSON."""
    return json.dumps(payload, sort_keys=True, indent=2)


def canonical_sha256(payload: dict[str, Any]) -> str:
    """Compute SHA-256 digest of canonical JSON payload."""
    return hashlib.sha256(to_canonical_json(payload).encode("utf-8")).hexdigest()


def to_csv_string(portfolio_output: dict[str, Any]) -> str:
    """Serialize portfolio pricing results to deterministic CSV."""
    fieldnames = [
        "accrued_interest",
        "clean_price",
        "compounding",
        "convexity",
        "currency",
        "dirty_price",
        "dv01",
        "error_code",
        "g_spread",
        "isin",
        "macaulay_duration",
        "message",
        "modified_duration",
        "price_yield_elasticity",
        "settlement_date",
        "status",
        "worst_workout_date",
        "yield_to_call",
        "yield_to_maturity",
        "yield_to_put",
        "yield_to_worst",
        "z_spread",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    for row in portfolio_output.get("results", []):
        writer.writerow(row)
    return buf.getvalue()


def load_json_file(path: str | Path) -> dict[str, Any]:
    """Load JSON file deterministically."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)
