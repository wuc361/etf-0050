"""Tradable-return and probability-calibration evaluation helpers.

These helpers deliberately separate three questions that are easy to conflate:
direction accuracy, probability quality, and the return a pre-open signal could
actually have captured after the opening print.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _clean(values) -> np.ndarray:
    return np.asarray(values, dtype=float)


def calibration_report(actual, probabilities, bins: int = 10) -> dict:
    """Return ECE/log-loss/Brier skill and equal-width reliability bins."""
    y = _clean(actual)
    p = np.clip(_clean(probabilities), 1e-6, 1 - 1e-6)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if len(y) == 0:
        return {"n": 0, "bins": []}
    base_rate = float(y.mean())
    brier = float(np.mean((p - y) ** 2))
    climatology_brier = float(np.mean((base_rate - y) ** 2))
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    ece = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (p >= lo) & (p < hi if i < bins - 1 else p <= hi)
        count = int(in_bin.sum())
        if not count:
            continue
        mean_p = float(p[in_bin].mean())
        observed = float(y[in_bin].mean())
        ece += count / len(y) * abs(mean_p - observed)
        rows.append({
            "lower": round(float(lo), 3),
            "upper": round(float(hi), 3),
            "n": count,
            "mean_probability": mean_p,
            "observed_rate": observed,
        })
    return {
        "n": int(len(y)),
        "base_rate": base_rate,
        "brier_score": brier,
        "climatology_brier_score": climatology_brier,
        "brier_skill_score": (1.0 - brier / climatology_brier) if climatology_brier else None,
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "expected_calibration_error": float(ece),
        "bins": rows,
    }


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> dict:
    """Wilson 95% interval for a proportion (naive: ignores time dependence)."""
    if n <= 0:
        return {"lower": None, "upper": None, "n": 0}
    phat = successes / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return {
        "lower": max(0.0, centre - half),
        "upper": min(1.0, centre + half),
        "n": int(n),
        "method": "Wilson 95%; naive, ignores time dependence and model selection",
    }


def _strategy_metrics(daily_returns: np.ndarray, positions: np.ndarray,
                      turnover: np.ndarray) -> dict:
    r = _clean(daily_returns)
    pos = _clean(positions)
    turn = _clean(turnover)
    equity = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(equity) if len(equity) else np.array([])
    drawdown = equity / peak - 1.0 if len(equity) else np.array([])
    vol = float(np.std(r, ddof=1) * math.sqrt(252)) if len(r) > 1 else 0.0
    mean = float(np.mean(r)) if len(r) else 0.0
    active = pos > 0
    return {
        "total_return": float(equity[-1] - 1.0) if len(equity) else 0.0,
        "annualized_return_arithmetic": mean * 252,
        "annualized_volatility": vol,
        "sharpe_rf0": (mean * 252 / vol) if vol else None,
        "max_drawdown": float(drawdown.min()) if len(drawdown) else 0.0,
        "exposure": float(active.mean()) if len(active) else 0.0,
        "turnover_total": float(turn.sum()),
        "turnover_per_day": float(turn.mean()) if len(turn) else 0.0,
        "position_changes": int(np.sum(turn > 0)),
        "active_win_rate": float(np.mean(r[active] > 0)) if active.any() else None,
        "n_days": int(len(r)),
    }


def _long_cash(returns: np.ndarray, signal_up: np.ndarray, cost_bps: float) -> dict:
    """Enter at the open / exit at the close on signal days only.

    ``cost_bps`` is charged per unit of turnover.  A day held from open to
    close therefore normally incurs an entry and an exit (2 units), except
    that consecutive signal days are treated as separate intraday round trips
    because the evaluated return itself is open-to-close.  This is the honest
    accounting for the stated holding period; it is not a multi-day position.
    """
    pos = (np.asarray(signal_up, dtype=bool)).astype(float)
    turnover = pos * 2.0
    net = pos * returns - turnover * cost_bps / 10000.0
    return _strategy_metrics(net, pos, turnover)


def tradable_evaluation(predictions: pd.DataFrame,
                        cost_bps_scenarios=(0, 5, 10, 20, 30)) -> dict:
    """Evaluate a pre-open signal on open-to-close returns.

    Required prediction columns: ``up_probability`` and
    ``open_to_close_return``.  Optional: ``close_to_close_return`` for the
    buy-and-hold benchmark and ``benchmark_signal_return`` (e.g. SOX overnight
    return known pre-open) for a simple sign-rule benchmark.
    """
    required = {"up_probability", "open_to_close_return"}
    if predictions is None or not required.issubset(predictions.columns):
        return {"status": "unavailable", "reason": "missing open_to_close_return"}
    frame = predictions.dropna(subset=list(required)).copy()
    if frame.empty:
        return {"status": "unavailable", "reason": "no tradable rows"}
    oc = _clean(frame["open_to_close_return"])
    model_signal = _clean(frame["up_probability"]) >= 0.5
    scenarios = {}
    for bps in cost_bps_scenarios:
        entry = {
            "cost_bps_per_turnover_unit": float(bps),
            "model_long_cash_open_to_close": _long_cash(oc, model_signal, bps),
            "always_long_open_to_close": _long_cash(
                oc, np.ones(len(oc), dtype=bool), bps),
        }
        if "benchmark_signal_return" in frame:
            bench = frame["benchmark_signal_return"]
            valid = bench.notna().to_numpy()
            if valid.any():
                entry["benchmark_sign_long_cash_open_to_close"] = _long_cash(
                    oc[valid], _clean(bench[valid]) > 0, bps)
        scenarios[str(bps)] = entry

    result = {
        "status": "ok",
        "definition": (
            "Pre-open signal; enter at that session's open and exit at its "
            "close. Long/cash only. Cost is charged per turnover unit, so a "
            "one-day open-to-close round trip is 2 units. Close-to-close and "
            "opening-gap accuracy are not tradable returns."
        ),
        "date_start": str(frame["date"].iloc[0]) if "date" in frame else None,
        "date_end": str(frame["date"].iloc[-1]) if "date" in frame else None,
        "n_days": int(len(frame)),
        "open_to_close_up_rate": float(np.mean(oc > 0)),
        "cost_sensitivity": scenarios,
    }
    if "close_to_close_return" in frame:
        cc_frame = frame.dropna(subset=["close_to_close_return"])
        cc = _clean(cc_frame["close_to_close_return"])
        if len(cc):
            # Buy-and-hold: one position held across the whole window.  Cost
            # is not deducted here; it is a single round trip over ~4 years
            # and is disclosed separately from the daily strategy costs.
            result["buy_and_hold_close_to_close"] = _strategy_metrics(
                cc, np.ones(len(cc)), np.zeros(len(cc)))
            result["buy_and_hold_note"] = (
                "Gross of a single round-trip cost; includes overnight gaps, "
                "unlike the open-to-close strategies above."
            )
    return result
