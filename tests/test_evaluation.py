"""Synthetic-data tests for time alignment, costs, gates and calibration.

Run with:  python -m unittest discover -s tests -v
No network access and no paid data are used.
"""
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import calibration_report, tradable_evaluation, wilson_interval
from features import build_features
from market_context import add_institutional_features, institutional_feature_status
from model import (CORE_FEATURES, evaluate_horizon,
                   purged_time_series_splits, select_model_features)
from run_daily import build_next_session_row_with_metadata


def _frame(dates, close, adj_close=None, open_=None):
    close = np.asarray(close, dtype=float)
    frame = pd.DataFrame({
        "Open": np.asarray(open_, dtype=float) if open_ is not None else close,
        "High": close * 1.01,
        "Low": close * 0.99,
        "Close": close,
        "Volume": np.full(len(close), 1000.0),
    }, index=pd.DatetimeIndex(dates))
    if adj_close is not None:
        adj = np.asarray(adj_close, dtype=float)
        frame["Adj Close"] = adj
        factor = adj / close
        frame["AdjOpen"] = frame["Open"] * factor
        frame["AdjHigh"] = frame["High"] * factor
        frame["AdjLow"] = frame["Low"] * factor
        frame["AdjClose"] = adj
    return frame


class TestAdjustedLabels(unittest.TestCase):
    def test_ex_dividend_drop_is_not_a_loss_in_adjusted_label(self):
        dates = pd.bdate_range("2026-01-05", periods=8)
        # Raw price drops 100 -> 98 on the ex-dividend day, but total return
        # is flat, so the adjusted label for that session must be "not down"
        # relative to the adjusted previous close (98 vs 98 -> not >).
        raw_close = [100, 100, 100, 98, 99, 99, 99, 99]
        adj_close = [98, 98, 98, 98, 99, 99, 99, 99]
        raw = {"0050.TW": _frame(dates, raw_close, adj_close,
                                 open_=[100, 100, 100, 98, 98.5, 99, 99, 99])}
        out = build_features(raw)
        ex_day = dates[3]
        self.assertAlmostEqual(out.loc[ex_day, "ret_close_to_close"], 0.0)
        # Open-to-close uses adjusted open/close.
        self.assertAlmostEqual(out.loc[dates[4], "ret_open_to_close"],
                               99 / (98.5 * 1.0) - 1, places=6)
        self.assertIn("target_open_to_close_up", out.columns)


class TestAsOfGuard(unittest.TestCase):
    def test_unfinished_bars_are_excluded(self):
        dates = pd.DatetimeIndex(["2026-12-08", "2026-12-09", "2026-12-10"])
        raw = {
            # Taiwan constituent with an unfinished 12-10 bar.
            "2330.TW": _frame(dates, [100, 101, 200]),
            # US ticker with an in-progress 12-10 session.
            "^SOX": _frame(dates, [100, 101, 50]),
            "0050.TW": _frame(dates, [100, 101, 102]),
        }
        columns = ["f_2330_TW_ret1", "f_SOX_ret1", "f_0050_TW_ret1"]
        # 2026-12-10 08:30 Taipei = 2026-12-09 19:30 New York (US 12-09 done,
        # US 12-10 not started; Taiwan 12-10 not yet open).
        as_of = datetime(2026, 12, 10, 0, 30, tzinfo=timezone.utc)
        row, meta = build_next_session_row_with_metadata(
            raw, columns, as_of=as_of, latest_taiwan_date="2026-12-09")
        # Taiwan features must come from 12-09 (101/100-1), not the 200 print.
        self.assertAlmostEqual(row.loc[0, "f_2330_TW_ret1"], 0.01)
        self.assertEqual(meta["feature_as_of"]["2330.TW"], "2026-12-09")
        self.assertEqual(meta["feature_as_of"]["^SOX"], "2026-12-09")
        self.assertEqual(meta["excluded_uncompleted_bars"]["2330.TW"], 1)
        self.assertIn("forecast_vintage_taipei", meta)


class TestInstitutionalGate(unittest.TestCase):
    def _records(self, n):
        dates = pd.bdate_range("2025-01-01", periods=n)
        return [{"date": d.date().isoformat(), "total_net_100m": 1.0,
                 "foreign_net_100m": 1.0, "trust_net_100m": 0.0,
                 "dealer_net_100m": 0.0} for d in dates], dates

    def test_short_history_is_display_only(self):
        records, dates = self._records(60)
        data = pd.DataFrame(index=pd.bdate_range("2021-01-01", periods=300))
        out = add_institutional_features(data.copy(), records)
        self.assertFalse(any(c.startswith("f_twse_") for c in out.columns))
        status = institutional_feature_status(records, trading_dates=data.index)
        self.assertFalse(status["in_model"])

    def test_long_history_columns_built_but_not_in_core_model(self):
        records, dates = self._records(260)
        data = pd.DataFrame(index=dates)
        out = add_institutional_features(data.copy(), records)
        self.assertIn("f_twse_total_net_100m", out.columns)
        # Built for display/research only; production model is core12.
        self.assertNotIn("f_twse_total_net_100m", CORE_FEATURES)
        # Status must not claim institutional features are in the model
        # just because the history/coverage gate passed.
        status = institutional_feature_status(records, trading_dates=dates)
        self.assertTrue(status["gate_passed"])
        self.assertFalse(status["in_model"])
        # Shifted: first row has no prior-day value.
        self.assertTrue(pd.isna(out["f_twse_total_net_100m"].iloc[0]))


class TestCostsAndBenchmarks(unittest.TestCase):
    def test_round_trip_cost_and_buy_and_hold(self):
        pred = pd.DataFrame({
            "date": ["2026-01-05", "2026-01-06", "2026-01-07"],
            "up_probability": [0.9, 0.1, 0.9],
            "open_to_close_return": [0.01, -0.02, 0.01],
            "close_to_close_return": [0.02, -0.01, 0.005],
            "benchmark_signal_return": [0.01, 0.01, -0.01],
        })
        result = tradable_evaluation(pred, cost_bps_scenarios=(0, 10))
        self.assertEqual(result["status"], "ok")
        gross = result["cost_sensitivity"]["0"]["model_long_cash_open_to_close"]
        # Long on days 1 and 3 only: 1.01 * 1.01 - 1.
        self.assertAlmostEqual(gross["total_return"], 1.01 * 1.01 - 1)
        self.assertAlmostEqual(gross["exposure"], 2 / 3)
        net = result["cost_sensitivity"]["10"]["model_long_cash_open_to_close"]
        # 10 bps per turnover unit, 2 units per held day, 2 held days.
        expected = (1.01 - 0.002) * (1.01 - 0.002) - 1
        self.assertAlmostEqual(net["total_return"], expected)
        self.assertLess(net["total_return"], gross["total_return"])
        bh = result["buy_and_hold_close_to_close"]
        self.assertAlmostEqual(bh["total_return"], 1.02 * 0.99 * 1.005 - 1)
        self.assertLess(bh["max_drawdown"], 0)


class TestCalibrationAndPurge(unittest.TestCase):
    def test_calibration_metrics(self):
        report = calibration_report([0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2])
        self.assertEqual(report["n"], 4)
        self.assertGreater(report["brier_skill_score"], 0)
        self.assertLess(report["expected_calibration_error"], 0.2)
        self.assertTrue(report["bins"])

    def test_wilson_interval_contains_point_estimate(self):
        ci = wilson_interval(60, 100)
        self.assertLess(ci["lower"], 0.6)
        self.assertGreater(ci["upper"], 0.6)

    def test_purged_splits_embargo(self):
        splits = purged_time_series_splits(400, n_splits=3, purge=2)
        for train_idx, valid_idx in splits:
            self.assertLess(train_idx.max(), valid_idx.min() - 2)


class TestCoreFeatureSet(unittest.TestCase):
    EXPECTED = [
        "f_0050_TW_ret1", "f_0050_TW_ret5", "f_0050_volatility20",
        "f_0050_ma20_gap", "f_SOX_ret1", "f_SOX_ret5", "f_IXIC_ret1",
        "f_TSM_ret1", "f_VIX_ret1", "f_TWD_X_ret1", "f_TWII_ret1",
        "f_EWT_ret1",
    ]

    def test_core_set_is_exactly_the_12_pre_specified_features(self):
        self.assertEqual(list(CORE_FEATURES), self.EXPECTED)

    def test_extra_factors_are_ignored_not_trained_on(self):
        columns = self.EXPECTED + ["f_2330_TW_ret1", "f_twse_total_net_100m",
                                   "f_0050_rsi14", "f_taifex_night_ret"]
        self.assertEqual(select_model_features(columns), self.EXPECTED)

    def test_missing_core_feature_fails_loudly(self):
        columns = [c for c in self.EXPECTED if c != "f_SOX_ret1"]
        with self.assertRaises(ValueError):
            select_model_features(columns)

    def test_evaluation_reports_core12_despite_extra_columns(self):
        rng = np.random.default_rng(7)
        n = 340
        dates = pd.bdate_range("2024-01-01", periods=n)
        data = pd.DataFrame(
            {name: rng.normal(0, 0.01, n) for name in self.EXPECTED},
            index=dates)
        # A perfectly predictive non-core column must not enter the model.
        data["target_1d"] = (data["f_SOX_ret1"] > 0).astype(float)
        data["f_leak_perfect"] = data["target_1d"]
        data["ret_open_to_close"] = rng.normal(0, 0.01, n)
        data["ret_close_to_close"] = rng.normal(0, 0.01, n)
        data["ret_gap"] = rng.normal(0, 0.01, n)
        report, _ = evaluate_horizon(data, "target_1d", horizon=1,
                                     test_window=40, min_train=250)
        self.assertEqual(report["feature_count"], 12)
        self.assertEqual(report["features"], self.EXPECTED)

    def test_feature_pipeline_still_builds_core_and_research_factors(self):
        dates = pd.bdate_range("2026-01-05", periods=40)
        rng = np.random.default_rng(3)
        raw = {}
        for ticker in ("0050.TW", "^SOX", "^IXIC", "TSM", "^VIX",
                       "TWD=X", "^TWII", "EWT", "2330.TW"):
            close = 100 * np.cumprod(1 + rng.normal(0, 0.01, len(dates)))
            raw[ticker] = _frame(dates, close)
        out = build_features(raw)
        for name in self.EXPECTED:
            self.assertIn(name, out.columns)
        # Non-core factors are retained for display/research.
        self.assertIn("f_2330_TW_ret1", out.columns)
        self.assertIn("f_0050_rsi14", out.columns)
        self.assertEqual(select_model_features(out), self.EXPECTED)


if __name__ == "__main__":
    unittest.main()
