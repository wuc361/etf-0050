from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, recall_score, balanced_accuracy_score, brier_score_loss
import joblib

from evaluation import calibration_report, wilson_interval

# Pre-registered production model.  Candidates are still evaluated and fully
# reported, but the production choice is NOT made on the same out-of-sample
# window that is then quoted as evidence (that selection inflates the report).
PRODUCTION_MODEL = "Logistic Regression"

# Production feature set: 12 pre-specified core features.
#
# A 2026-12-11 ablation on the same expanding-window OOS window
# (2022-11-22..2026-12-10, n=981) found this core set beat the full
# 77-feature set on target_1d (accuracy 0.689 vs 0.621, Brier 0.194 vs
# 0.226) and on the opening-gap target, while open-to-close stayed ~50%
# for both.  The core set was specified from the audit (0050 momentum /
# volatility / MA20 gap + SOX, NASDAQ, TSM ADR, VIX, TWD FX, TWII, EWT),
# not searched over subsets, but the switch decision still used that OOS
# window, so it carries selection bias: treat the gap as evidence for
# simplification, not as a guaranteed forward edge, and re-check on the
# untouched forward window as live vintages accumulate.
#
# All other f_* columns (constituents, technicals, institutional flows,
# TAIFEX night session, ...) are still computed and retained for display
# and research, but they no longer enter any production model, evaluation
# or candidate comparison.  Re-admitting a feature requires it to prove
# out-of-sample value first; do not silently widen this tuple.
CORE_FEATURES = (
    "f_0050_TW_ret1",
    "f_0050_TW_ret5",
    "f_0050_volatility20",
    "f_0050_ma20_gap",
    "f_SOX_ret1",
    "f_SOX_ret5",
    "f_IXIC_ret1",
    "f_TSM_ret1",
    "f_VIX_ret1",
    "f_TWD_X_ret1",
    "f_TWII_ret1",
    "f_EWT_ret1",
)

# Backwards-readable alias: the model feature set IS the core set.
MODEL_FEATURES = CORE_FEATURES


def select_model_features(data):
    """Return the production feature list, failing loudly if any is absent.

    Silently training on a subset (e.g. because a ticker download failed
    and its column vanished) would change the model without anyone
    noticing, so a missing core feature is an error, not a fallback.
    """
    columns = list(getattr(data, "columns", data))
    missing = [name for name in CORE_FEATURES if name not in columns]
    if missing:
        raise ValueError(f"核心特徵缺失，拒絕以子集訓練模型：{missing}")
    return list(CORE_FEATURES)

OUT = Path("artifacts")
OUT.mkdir(exist_ok=True)

def purged_time_series_splits(n_samples, n_splits=3, purge=0):
    """Expanding calibration folds with an embargo before each validation block.

    Multi-day labels overlap neighbouring rows; without purging, calibration
    training rows can contain outcomes from inside the validation block.
    """
    if n_samples < (n_splits + 1) * 10:
        n_splits = max(2, n_samples // 50)
    fold_size = n_samples // (n_splits + 1)
    splits = []
    for i in range(n_splits):
        valid_start = fold_size * (i + 1)
        valid_end = n_samples if i == n_splits - 1 else fold_size * (i + 2)
        train_end = max(10, valid_start - max(0, purge))
        splits.append((np.arange(0, train_end), np.arange(valid_start, valid_end)))
    return splits


def _make_model(model_name="Logistic Regression", n_splits=3, horizon=1, n_samples=None):
    """Chronologically calibrated candidates for comparable probability forecasts."""
    if model_name == "Logistic Regression":
        base = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, class_weight=None))
        ])
    elif model_name == "Random Forest":
        base = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", RandomForestClassifier(
                n_estimators=80, max_depth=5, min_samples_leaf=8,
                class_weight="balanced_subsample", random_state=42, n_jobs=-1
            ))
        ])
    elif model_name == "Extra Trees":
        base = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", ExtraTreesClassifier(
                n_estimators=80, max_depth=5, min_samples_leaf=8,
                class_weight="balanced", random_state=42, n_jobs=-1
            ))
        ])
    else:
        raise ValueError(f"Unknown model: {model_name}")
    if n_samples:
        cv = purged_time_series_splits(
            n_samples, n_splits=n_splits, purge=max(0, horizon - 1))
    else:
        from sklearn.model_selection import TimeSeriesSplit
        cv = TimeSeriesSplit(n_splits=n_splits)
    return CalibratedClassifierCV(
        estimator=base, method="sigmoid", cv=cv, ensemble=True
    )

def _bounded_probabilities(values):
    # A noisy market-direction model should not communicate mathematical certainty.
    return np.clip(np.asarray(values, dtype=float), 0.01, 0.99)

def walk_forward_evaluate(data, test_window=40, min_train=250):
    return evaluate_horizon(data, "target", horizon=1, test_window=test_window, min_train=min_train)

def _horizon_from_target(target_col):
    for horizon in (3, 2):
        if target_col.endswith(f"_{horizon}d"):
            return horizon
    return 1


def fit_latest_model(data, target_col="target", model_name="Logistic Regression"):
    df = data.dropna(subset=[target_col]).copy()
    features = select_model_features(df)
    model = _make_model(
        model_name, n_splits=5, horizon=_horizon_from_target(target_col),
        n_samples=len(df)).fit(df[features], df[target_col].astype(int))
    joblib.dump({"model": model, "features": features, "target": target_col}, OUT / f"latest_model_{target_col}.joblib")
    return model, features

def save_report(report, predictions):
    OUT.mkdir(exist_ok=True)
    (OUT / "backtest_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    predictions.to_csv(OUT / "predictions.csv", index=False)

def evaluate_horizon(data, target_col, horizon=1, test_window=40, min_train=250, model_name="Logistic Regression"):
    """Purged expanding-window evaluation for one cumulative forecast horizon."""
    df = data.dropna(subset=[target_col]).copy()
    features = select_model_features(df)
    df = df.dropna(subset=features, how="all")
    if len(df) < min_train + 20:
        raise ValueError(f"{target_col} 有效資料不足：{len(df)} 筆")
    predictions = []
    start = min_train + (horizon - 1)
    while start < len(df):
        end = min(start + test_window, len(df))
        train_end = max(0, start - (horizon - 1))
        train, test = df.iloc[:train_end], df.iloc[start:end]
        if len(train) < min_train:
            break
        estimator = _make_model(model_name, horizon=horizon, n_samples=len(train))
        estimator.fit(train[features], train[target_col].astype(int))
        probabilities = _bounded_probabilities(estimator.predict_proba(test[features])[:, 1])
        for (_, row), probability in zip(test.iterrows(), probabilities):
            actual = int(row[target_col])
            dt = row.name
            predictions.append({
                "date": str(pd.Timestamp(dt).date()),
                "up_probability": float(probability),
                "prediction": "UP" if probability >= .5 else "DOWN",
                "actual": "UP" if actual == 1 else "DOWN",
                "correct": bool((probability >= .5) == (actual == 1)),
                # Realisable-return columns for tradable evaluation.  These
                # are outcomes, never features.
                "open_to_close_return": (
                    float(row["ret_open_to_close"])
                    if "ret_open_to_close" in test and pd.notna(row["ret_open_to_close"]) else np.nan),
                "close_to_close_return": (
                    float(row["ret_close_to_close"])
                    if "ret_close_to_close" in test and pd.notna(row["ret_close_to_close"]) else np.nan),
                "gap_return": (
                    float(row["ret_gap"])
                    if "ret_gap" in test and pd.notna(row["ret_gap"]) else np.nan),
                "benchmark_signal_return": (
                    float(row["f_SOX_ret1"])
                    if "f_SOX_ret1" in test and pd.notna(row["f_SOX_ret1"]) else np.nan),
            })
        start = end
    if not predictions:
        raise ValueError(f"{target_col} 沒有可用的樣本外預測")
    pred = pd.DataFrame(predictions)
    actual = (pred["actual"] == "UP").astype(int)
    predicted = (pred["prediction"] == "UP").astype(int)
    accuracy = float(accuracy_score(actual, predicted))
    base_rate = float(actual.mean())
    majority_baseline = max(base_rate, 1.0 - base_rate)
    calibration = calibration_report(actual, pred["up_probability"])
    balanced = float(balanced_accuracy_score(actual, predicted))
    # Evidence grade is descriptive, not a trading signal: a horizon whose
    # probabilities are worse than climatology should not be presented with
    # the same confidence as one that beats its baselines.
    if (calibration.get("brier_skill_score") or 0) > 0 and balanced > 0.55:
        evidence = "moderate"
    elif (calibration.get("brier_skill_score") or 0) > 0 and balanced > 0.52:
        evidence = "weak"
    else:
        evidence = "insufficient_vs_baseline"
    report = {
        "accuracy": accuracy,
        "accuracy_wilson_95ci": wilson_interval(int(pred["correct"].sum()), len(pred)),
        "balanced_accuracy": balanced,
        "up_recall": float(recall_score(actual, predicted, zero_division=0)),
        "brier_score": float(brier_score_loss(actual, pred["up_probability"])),
        "calibration": calibration,
        "evidence_grade": evidence,
        "majority_baseline_accuracy": majority_baseline,
        "accuracy_lift_vs_baseline": accuracy - majority_baseline,
        "base_rate": base_rate,
        "n_test": int(len(pred)),
        "date_start": str(pred["date"].iloc[0]),
        "date_end": str(pred["date"].iloc[-1]),
        "model_name": model_name,
        "feature_count": len(features),
        "features": features,
    }
    return report, pred


def compare_models_walk_forward(data, target_col="target_1d", test_window=40, min_train=250):
    """Compare calibrated candidates on identical expanding-window out-of-sample folds."""
    df = data.dropna(subset=[target_col]).copy()
    features = select_model_features(df)
    df = df.dropna(subset=features, how="all")
    if len(df) < min_train + 20:
        return {"status": "insufficient_data", "models": [], "selected_model": "Logistic Regression"}
    names = ["Logistic Regression", "Random Forest", "Extra Trees"]
    predictions = {name: [] for name in names}
    start = min_train
    while start < len(df):
        end = min(start + test_window, len(df))
        train, test = df.iloc[:start], df.iloc[start:end]
        for name in names:
            estimator = _make_model(name, horizon=_horizon_from_target(target_col),
                                    n_samples=len(train))
            estimator.fit(train[features], train[target_col].astype(int))
            probability = _bounded_probabilities(estimator.predict_proba(test[features])[:, 1])
            for dt, p, actual in zip(test.index, probability, test[target_col].astype(int)):
                predictions[name].append((str(dt.date()), float(p), int(actual)))
        start = end
    reports = []
    for name, rows in predictions.items():
        if not rows:
            continue
        pred = pd.DataFrame(rows, columns=["date", "probability", "actual"])
        direction = (pred["probability"] >= .5).astype(int)
        actual = pred["actual"]
        calibration = calibration_report(actual, pred["probability"])
        reports.append({
            "name": name,
            "accuracy": float(accuracy_score(actual, direction)),
            "accuracy_wilson_95ci": wilson_interval(
                int((direction == actual).sum()), len(pred)),
            "balanced_accuracy": float(balanced_accuracy_score(actual, direction)),
            "brier_score": float(brier_score_loss(actual, pred["probability"])),
            "brier_skill_score": calibration.get("brier_skill_score"),
            "log_loss": calibration.get("log_loss"),
            "expected_calibration_error": calibration.get("expected_calibration_error"),
            "n_test": int(len(pred)),
            "majority_baseline_accuracy": float(max(actual.mean(), 1 - actual.mean()))
        })
    # Do NOT select the production model on this same out-of-sample window and
    # then quote the winner's numbers as evidence: that is selection bias.
    # The production model is fixed in advance; candidates are reported in
    # full as exploratory comparisons only.  Changing the fixed choice should
    # be justified on a later, untouched forward window.
    return {"status": "ok" if reports else "no_predictions", "target": target_col,
            "method": "identical expanding-window out-of-sample folds; purged sigmoid calibration",
            "selection_rule": (
                "production model fixed in advance (Logistic Regression); "
                "candidate OOS results are exploratory and were not used to "
                "select the production model on this window"),
            "selected_model": PRODUCTION_MODEL,
            "production_model": PRODUCTION_MODEL, "models": reports,
            "feature_count": len(features), "features": features}


def _select_from_past(reports):
    """Guardrailed selection using only already-observed validation rows."""
    eligible = [r for r in reports
                if r["balanced_accuracy"] > 0.52 and r["brier_score"] < 0.25
                and r["balanced_accuracy"] > (2 * r["majority_baseline_accuracy"] - 1) * 0.5 + 0.5]
    if not eligible:
        return PRODUCTION_MODEL
    return max(eligible, key=lambda r: (r["balanced_accuracy"], -r["brier_score"]))["name"]


def prequential_model_selection_evaluation(data, target_col="target_1d", horizon=1,
                                           test_window=40, min_train=250):
    """Honest adaptive model selection (prequential / nested in time).

    All candidates are trained each fold, but the model whose prediction is
    recorded for a fold is chosen using only candidate performance on
    earlier folds.  The quoted report therefore never selects on the same
    rows it evaluates, unlike picking the best model on the full OOS window
    afterwards.  ``selected_model_for_live`` applies the same rule to all
    observed folds, which is legitimate for the next, unseen session.
    """
    df = data.dropna(subset=[target_col]).copy()
    features = select_model_features(df)
    df = df.dropna(subset=features, how="all")
    if len(df) < min_train + 20:
        raise ValueError(f"{target_col} 有效資料不足：{len(df)} 筆")
    names = ["Logistic Regression", "Random Forest", "Extra Trees"]
    candidate_rows = {name: [] for name in names}
    selected_rows = []
    selection_counts = {name: 0 for name in names}
    start = min_train + (horizon - 1)
    while start < len(df):
        end = min(start + test_window, len(df))
        train_end = max(0, start - (horizon - 1))
        train, test = df.iloc[:train_end], df.iloc[start:end]
        if len(train) < min_train:
            break
        # Select BEFORE seeing this fold's outcomes.
        past_reports = []
        for name in names:
            rows = candidate_rows[name]
            if len(rows) >= 80:
                past = pd.DataFrame(rows, columns=["date", "probability", "actual"])
                direction = (past["probability"] >= .5).astype(int)
                past_reports.append({
                    "name": name,
                    "balanced_accuracy": float(balanced_accuracy_score(past["actual"], direction)),
                    "brier_score": float(brier_score_loss(past["actual"], past["probability"])),
                    "majority_baseline_accuracy": float(max(past["actual"].mean(), 1 - past["actual"].mean())),
                })
        chosen = _select_from_past(past_reports) if past_reports else PRODUCTION_MODEL
        selection_counts[chosen] += 1
        fold_predictions = {}
        for name in names:
            estimator = _make_model(name, horizon=horizon, n_samples=len(train))
            estimator.fit(train[features], train[target_col].astype(int))
            fold_predictions[name] = _bounded_probabilities(
                estimator.predict_proba(test[features])[:, 1])
        for (_, row), probability in zip(test.iterrows(), fold_predictions[chosen]):
            actual = int(row[target_col])
            selected_rows.append({
                "date": str(pd.Timestamp(row.name).date()),
                "up_probability": float(probability),
                "prediction": "UP" if probability >= .5 else "DOWN",
                "actual": "UP" if actual == 1 else "DOWN",
                "correct": bool((probability >= .5) == (actual == 1)),
                "selected_model": chosen,
                "open_to_close_return": float(row["ret_open_to_close"]) if "ret_open_to_close" in test and pd.notna(row["ret_open_to_close"]) else np.nan,
                "close_to_close_return": float(row["ret_close_to_close"]) if "ret_close_to_close" in test and pd.notna(row["ret_close_to_close"]) else np.nan,
                "gap_return": float(row["ret_gap"]) if "ret_gap" in test and pd.notna(row["ret_gap"]) else np.nan,
                "benchmark_signal_return": float(row["f_SOX_ret1"]) if "f_SOX_ret1" in test and pd.notna(row["f_SOX_ret1"]) else np.nan,
            })
        # Only now do this fold's outcomes enter the selection history.
        for name in names:
            for (_, row), probability in zip(test.iterrows(), fold_predictions[name]):
                candidate_rows[name].append(
                    (str(pd.Timestamp(row.name).date()), float(probability), int(row[target_col])))
        start = end
    if not selected_rows:
        raise ValueError(f"{target_col} 沒有可用的樣本外預測")
    pred = pd.DataFrame(selected_rows)
    actual = (pred["actual"] == "UP").astype(int)
    predicted = (pred["prediction"] == "UP").astype(int)
    calibration = calibration_report(actual, pred["up_probability"])
    balanced = float(balanced_accuracy_score(actual, predicted))
    accuracy = float(accuracy_score(actual, predicted))
    base_rate = float(actual.mean())
    candidate_reports = []
    for name in names:
        rows = pd.DataFrame(candidate_rows[name], columns=["date", "probability", "actual"])
        direction = (rows["probability"] >= .5).astype(int)
        cal = calibration_report(rows["actual"], rows["probability"])
        candidate_reports.append({
            "name": name,
            "accuracy": float(accuracy_score(rows["actual"], direction)),
            "accuracy_wilson_95ci": wilson_interval(int((direction == rows["actual"]).sum()), len(rows)),
            "balanced_accuracy": float(balanced_accuracy_score(rows["actual"], direction)),
            "brier_score": float(brier_score_loss(rows["actual"], rows["probability"])),
            "brier_skill_score": cal.get("brier_skill_score"),
            "log_loss": cal.get("log_loss"),
            "expected_calibration_error": cal.get("expected_calibration_error"),
            "n_test": int(len(rows)),
            "majority_baseline_accuracy": float(max(rows["actual"].mean(), 1 - rows["actual"].mean())),
        })
    report = {
        "accuracy": accuracy,
        "accuracy_wilson_95ci": wilson_interval(int(pred["correct"].sum()), len(pred)),
        "balanced_accuracy": balanced,
        "up_recall": float(recall_score(actual, predicted, zero_division=0)),
        "brier_score": float(brier_score_loss(actual, pred["up_probability"])),
        "calibration": calibration,
        "evidence_grade": ("moderate" if (calibration.get("brier_skill_score") or 0) > 0 and balanced > 0.55
                           else "weak" if (calibration.get("brier_skill_score") or 0) > 0 and balanced > 0.52
                           else "insufficient_vs_baseline"),
        "majority_baseline_accuracy": max(base_rate, 1 - base_rate),
        "accuracy_lift_vs_baseline": accuracy - max(base_rate, 1 - base_rate),
        "base_rate": base_rate,
        "n_test": int(len(pred)),
        "date_start": str(pred["date"].iloc[0]),
        "date_end": str(pred["date"].iloc[-1]),
        "model_name": "prequential selection",
        "selection_method": "each fold selected using only earlier folds (prequential)",
        "selection_counts": selection_counts,
        "selected_model_for_live": _select_from_past(candidate_reports),
        "candidate_models_exploratory": candidate_reports,
        "feature_count": len(features),
        "features": features,
    }
    return report, pred
