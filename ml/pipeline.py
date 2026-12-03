"""Training pipeline: clean, split 70/20/10, tune, train both candidates,
choose on the validation set, report on the untouched test set.

Two models are trained the same way, one per prediction task:

  semester   all courses together. Under-perform = final GPA of 1.50 or below.
  course     one course.           Under-perform = final course score below 45%.

Steps (sections 3.5, 3.8.4 and 3.10.2 of the seminar report):

 1. clean: remove duplicates, exclude (never impute) records missing an
    indicator, drop out-of-range values, label each record from its actual
    outcome
 2. split by student, stratified: 70% training, 20% testing, 10% validation
 3. tune Random Forest and Logistic Regression by grid search with
    cross-validation inside the training set
 4. fit both on the training set
 5. on the validation set: calibrate each model's score into an honest chance,
    choose the decision threshold, and choose the model
 6. on the test set, touched only now: accuracy, precision, recall,
    specificity, F1, ROC AUC, PR AUC, Brier score, confusion matrix
 7. test H0 (the indicators carry no relationship with the outcome)
 8. save the model with its calibration, threshold and a full training report
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import stats
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_validate,
    learning_curve,
    permutation_test_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import COURSE_PASS_MARK, GPA_UNDER, OUTCOME_PASS, OUTCOME_UNDER, generate

BASE = Path(__file__).resolve().parent
SEMESTER, COURSE = "semester", "course"
KINDS = {
    SEMESTER: {
        "label": "All courses together",
        "file": "semester_records.csv",
        "outcome_column": "final_gpa",
        "target": f"Under-perform when the final semester GPA is {GPA_UNDER:.2f} or below",
        "inputs": "CA and attendance averaged over all courses, and the previous GPA",
    },
    COURSE: {
        "label": "One course",
        "file": "course_records.csv",
        "outcome_column": "final_score",
        "target": f"Under-perform when the final score in the course is below {COURSE_PASS_MARK}%",
        "inputs": "CA and attendance in that course, and the previous GPA",
    },
}

FEATURES = ["ca_score", "attendance_rate", "previous_result"]
FEATURE_LABELS = {
    "ca_score": "Continuous assessment",
    "attendance_rate": "Attendance",
    "previous_result": "Previous result",
}
RF_NAME = "Random Forest"
LR_NAME = "Logistic Regression"
SEED = 42
SPLIT = {"train": 0.70, "test": 0.20, "validation": 0.10}
TIE_MARGIN = 0.005  # validation F1 gap below which the simpler model is preferred
HIGH_FROM = 0.5     # calibrated chance: more likely than not
THRESHOLD_RANGE = (0.10, 0.50)  # where the validation set may put the flag threshold
_EPS = 1e-3


def data_path(kind: str = SEMESTER) -> Path:
    return BASE / "data" / KINDS[kind]["file"]


def model_path(kind: str = SEMESTER) -> Path:
    return BASE / "artifacts" / f"model_{kind}.joblib"


def metrics_path(kind: str = SEMESTER) -> Path:
    return BASE / "artifacts" / f"metrics_{kind}.json"


def _logit(score):
    s = np.clip(np.asarray(score, dtype=float), _EPS, 1 - _EPS)
    return np.log(s / (1 - s))


def calibrate(score, calibration: dict | None):
    """Turn the model's raw score into an honest chance.

    Both candidates are trained with balanced class weights so they do not
    ignore the under-performing minority. That makes them good at ranking
    students but inflates the raw score. Platt scaling (a two-parameter
    logistic curve fitted on the validation set) maps the score back to the
    rate actually observed.
    """
    if not calibration:
        return np.asarray(score, dtype=float)
    z = calibration["a"] * _logit(score) + calibration["b"]
    return 1.0 / (1.0 + np.exp(-z))


def band_for(chance: float, threshold: float) -> str:
    """Low: below the intervention threshold. Medium: flagged for attention,
    but the chance is under 50%. High: the chance is 50% or above."""
    if chance >= HIGH_FROM:
        return "High"
    return "Medium" if chance >= threshold else "Low"


class DatasetError(ValueError):
    """Raised when a training file cannot be used."""


def ensure_dataset(kind: str = SEMESTER) -> Path:
    path = data_path(kind)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        semester_df, course_df = generate()
        semester_df.to_csv(data_path(SEMESTER), index=False)
        course_df.to_csv(data_path(COURSE), index=False)
    return path


def clean(raw: pd.DataFrame, kind: str = SEMESTER) -> tuple[pd.DataFrame, dict]:
    """Apply the cleaning rules from section 3.5 and report what was removed.

    The label comes from the actual outcome: `final_gpa` (with `gpa_scale`)
    for semester records, `final_score` for course records. A file that only
    has an `outcome` column of Pass / Under-perform is accepted as labelled.
    """
    df = raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    rows_raw = len(df)

    if "previous_result" not in df.columns:
        if {"previous_gpa", "gpa_scale"} <= set(df.columns):
            df["previous_result"] = (
                pd.to_numeric(df["previous_gpa"], errors="coerce")
                / pd.to_numeric(df["gpa_scale"], errors="coerce")
                * 100
            )
        else:
            raise DatasetError(
                "The file needs a previous_result column (percent), or both "
                "previous_gpa and gpa_scale."
            )
    outcome_col = KINDS[kind]["outcome_column"]
    label_col = outcome_col if outcome_col in df.columns else "outcome"
    missing_cols = [c for c in FEATURES if c not in df.columns]
    if label_col not in df.columns:
        missing_cols.append(f"{outcome_col} (or outcome)")
    if missing_cols:
        raise DatasetError("Missing column(s): " + ", ".join(missing_cols))

    # Names never reach the model (section 3.5.1).
    df = df.drop(columns=[c for c in ("full_name", "name") if c in df.columns])

    before = len(df)
    df = df.drop_duplicates()
    duplicates = before - len(df)

    numeric = FEATURES + ([outcome_col] if label_col == outcome_col else [])
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    before = len(df)
    df = df.dropna(subset=FEATURES + [label_col])
    missing = before - len(df)

    before = len(df)
    in_range = df[FEATURES].ge(0).all(axis=1) & df[FEATURES].le(100).all(axis=1)
    df = df[in_range].copy()
    out_of_range = before - len(df)

    unknown_labels = 0
    if label_col == outcome_col:
        if kind == SEMESTER:
            df["target"] = (df[outcome_col] <= GPA_UNDER).astype(int)
        else:
            df["target"] = (df[outcome_col] < COURSE_PASS_MARK).astype(int)
        label_source = f"computed from {outcome_col}"
    else:
        label = df["outcome"].astype(str).str.strip().str.lower()
        under_words = {OUTCOME_UNDER.lower(), "underperform", "at risk", "fail", "1"}
        pass_words = {OUTCOME_PASS.lower(), "on track", "0"}
        known = label.isin(under_words | pass_words)
        unknown_labels = int((~known).sum())
        df = df[known].copy()
        df["target"] = label[known].isin(under_words).astype(int)
        label_source = "taken from the outcome column"

    if len(df) < 300:
        raise DatasetError(
            f"Only {len(df)} usable records remain after cleaning. At least 300 are needed."
        )
    if df["target"].nunique() < 2 or df["target"].sum() < 30 or (1 - df["target"]).sum() < 30:
        raise DatasetError("The file needs at least 30 Pass and 30 Under-perform records.")

    summary = {
        "rows_raw": int(rows_raw),
        "duplicates_removed": int(duplicates),
        "missing_removed": int(missing),
        "out_of_range_removed": int(out_of_range),
        "unknown_label_removed": unknown_labels,
        "rows_used": int(len(df)),
        "under_perform": int(df["target"].sum()),
        "pass": int((1 - df["target"]).sum()),
        "under_perform_share": round(float(df["target"].mean()), 4),
        "label_source": label_source,
    }
    return df, summary


def split_70_20_10(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row positions for training, testing and validation.

    The split is made on students, not rows, so a student with several
    records never appears on both sides, and it is stratified so each part
    keeps the same share of under-performing records.
    """
    if "ref_code" in df.columns:
        groups = df["ref_code"].astype(str).to_numpy()
    else:
        groups = np.arange(len(df)).astype(str)
    per_group = pd.Series(df["target"].to_numpy()).groupby(groups).max()
    ids, strata = per_group.index.to_numpy(), per_group.to_numpy()
    train_ids, rest_ids, _, rest_strata = train_test_split(
        ids, strata, test_size=SPLIT["test"] + SPLIT["validation"], stratify=strata,
        random_state=SEED)
    test_ids, val_ids = train_test_split(
        rest_ids, test_size=SPLIT["validation"] / (SPLIT["test"] + SPLIT["validation"]),
        stratify=rest_strata, random_state=SEED)
    position = np.arange(len(df))
    pick = lambda chosen: position[np.isin(groups, chosen)]
    return pick(train_ids), pick(test_ids), pick(val_ids)


DEFAULT_PARAMS = {
    RF_NAME: {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 10, "max_features": 2},
    LR_NAME: {"C": 1.0},
}
# Hyperparameter search space, scored by cross-validation inside the training
# set. Neither the validation set nor the test set is used here.
PARAM_GRID = {
    RF_NAME: {
        "max_depth": [4, 6, 8, 10],
        "min_samples_leaf": [10, 25, 50],
        "max_features": [1, 2],
    },
    LR_NAME: {"clf__C": [0.01, 0.1, 1.0, 10.0, 100.0]},
}
LEARNING_SIZES = [250, 500, 1000, 2000, 4000, 8000, 12000, 16000, 24000]


def _candidates(params: dict | None = None) -> dict:
    params = params or {}
    rf = {**DEFAULT_PARAMS[RF_NAME], **params.get(RF_NAME, {})}
    lr = {**DEFAULT_PARAMS[LR_NAME], **params.get(LR_NAME, {})}
    return {
        RF_NAME: RandomForestClassifier(
            **rf, class_weight="balanced", random_state=SEED, n_jobs=-1,
            # Risk may never rise when CA, attendance or the previous result
            # improves. Without this a forest can learn small reversals from
            # noise, which is hard to defend to a lecturer.
            monotonic_cst=[-1, -1, -1],
        ),
        LR_NAME: Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(C=lr["C"], class_weight="balanced", max_iter=1000)),
            ]
        ),
    }


def _simplest_within_one_se(cv_results) -> int:
    """One-standard-error rule: of the settings whose score is within one
    standard error of the best, take the simplest. It avoids picking a
    heavier model for a gain that is only noise."""
    mean = cv_results["mean_test_score"]
    best = int(mean.argmax())
    n_folds = sum(1 for k in cv_results if k.startswith("split") and k.endswith("_test_score"))
    cutoff = mean[best] - cv_results["std_test_score"][best] / np.sqrt(n_folds)

    def complexity(p):
        if "clf__C" in p:
            return (p["clf__C"],)
        return (p["max_depth"], -p["min_samples_leaf"], p["max_features"])

    ok = [i for i in range(len(mean)) if mean[i] >= cutoff]
    return min(ok, key=lambda i: complexity(cv_results["params"][i]))


def tune(X_train, y_train, groups) -> tuple[dict, dict]:
    """Grid search for both candidates. Returns the chosen settings and a report."""
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    best, report = {}, {}
    for name, model in _candidates().items():
        if name == RF_NAME:
            model.set_params(n_estimators=100)  # lighter forest while searching
        search = GridSearchCV(model, PARAM_GRID[name], scoring="average_precision", cv=cv,
                              n_jobs=1, refit=False)
        search.fit(X_train, y_train, groups=groups)
        res = search.cv_results_
        pick = _simplest_within_one_se(res)
        chosen = {k.replace("clf__", ""): v for k, v in res["params"][pick].items()}
        best[name] = chosen
        scores = res["mean_test_score"]
        report[name] = {
            "combinations": int(len(scores)),
            "chosen_params": chosen,
            "chosen_cv_score": round(float(scores[pick]), 4),
            "best_cv_score": round(float(scores.max()), 4),
            "worst_cv_score": round(float(scores.min()), 4),
            "scoring": "PR AUC, 3-fold on the training set",
        }
    return best, report


def _scores(y_true, chance, threshold: float) -> dict:
    """Every reported metric, from the calibrated chance and the threshold."""
    pred = (chance >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "specificity": round(float(tn / (tn + fp)) if tn + fp else 0.0, 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, chance)), 4),
        "pr_auc": round(float(average_precision_score(y_true, chance)), 4),
        "brier": round(float(brier_score_loss(y_true, chance)), 4),
    }


def _fit_calibration(raw_val, y_val) -> dict:
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(raw_val).reshape(-1, 1), y_val)
    return {"method": "Platt scaling, fitted on the validation set",
            "a": float(platt.coef_[0, 0]), "b": float(platt.intercept_[0])}


def _choose_threshold(chance_val, y_val) -> tuple[float, float]:
    """The chance from which a student is flagged: the value between 10% and
    50% that gives the best F1 on the validation set."""
    grid = np.round(np.arange(THRESHOLD_RANGE[0], THRESHOLD_RANGE[1] + 1e-9, 0.01), 2)
    f1s = [f1_score(y_val, chance_val >= t, zero_division=0) for t in grid]
    best = int(np.argmax(f1s))
    return float(grid[best]), float(f1s[best])


def _learning_curve(model, X_train, y_train, groups) -> list[dict]:
    """Does more data still help? Train on growing slices, score on 5 folds."""
    limit = int(len(y_train) * 0.8)
    sizes = [n for n in LEARNING_SIZES if n < limit * 0.9] + [int(limit * 0.97)]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    n_used, train_scores, val_scores = learning_curve(
        clone(model), X_train, y_train, groups=groups, train_sizes=sizes, cv=cv,
        scoring="average_precision", shuffle=True, random_state=SEED,
    )
    return [
        {"rows": int(n), "train": round(float(t.mean()), 4),
         "cv": round(float(v.mean()), 4), "cv_std": round(float(v.std()), 4)}
        for n, t, v in zip(n_used, train_scores, val_scores)
    ]


def train(kind: str = SEMESTER, data_file: Path | None = None, permutations: int = 100,
          save: bool = True, tune_models: bool = True, params: dict | None = None) -> dict:
    """Train, select and (optionally) deploy the model for one prediction task.

    tune_models=True runs the grid search. With tune_models=False the settings
    in `params` (or the defaults) are used, which is what the browser does.
    """
    if kind not in KINDS:
        raise DatasetError(f"Unknown model type '{kind}'.")
    path = Path(data_file) if data_file else ensure_dataset(kind)
    try:
        raw = pd.read_csv(path)
    except Exception as exc:  # unreadable upload
        raise DatasetError(f"The file could not be read as CSV ({exc}).") from exc
    df, data_summary = clean(raw, kind)
    df = df.reset_index(drop=True)

    X = df[FEATURES].to_numpy(dtype=float)
    y = df["target"].to_numpy()
    groups = (df["ref_code"].astype(str).to_numpy() if "ref_code" in df.columns
              else np.arange(len(df)).astype(str))
    i_train, i_test, i_val = split_70_20_10(df)
    X_train, y_train, g_train = X[i_train], y[i_train], groups[i_train]
    X_test, y_test = X[i_test], y[i_test]
    X_val, y_val = X[i_val], y[i_val]
    data_summary.update(
        train_rows=int(len(y_train)), test_rows=int(len(y_test)), validation_rows=int(len(y_val)),
        split="70% training, 20% testing, 10% validation, by student, stratified",
        split_shares={k: round(v / len(y), 4) for k, v in
                      (("train", len(y_train)), ("test", len(y_test)), ("validation", len(y_val)))},
        under_share={"train": round(float(y_train.mean()), 4), "test": round(float(y_test.mean()), 4),
                     "validation": round(float(y_val.mean()), 4)},
    )

    tuning = None
    if tune_models:
        params, tuning = tune(X_train, y_train, g_train)
    params = params or {}

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scoring = ["accuracy", "f1", "roc_auc", "average_precision"]
    fitted, results, correct, chances = {}, {}, {}, {}
    for name, model in _candidates(params).items():
        cv_res = cross_validate(model, X_train, y_train, groups=g_train, cv=cv, scoring=cv_scoring)
        started = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - started

        # Validation set: calibration and the decision threshold.
        calibration = _fit_calibration(model.predict_proba(X_val)[:, 1], y_val)
        chance_val = calibrate(model.predict_proba(X_val)[:, 1], calibration)
        threshold, _ = _choose_threshold(chance_val, y_val)

        # Test set: reported, never used to choose anything.
        chance_test = calibrate(model.predict_proba(X_test)[:, 1], calibration)
        pred = (chance_test >= threshold).astype(int)
        correct[name] = pred == y_test
        chances[name] = chance_test
        chance_train = calibrate(model.predict_proba(X_train)[:, 1], calibration)

        # Computational efficiency (section 1.8): one record at a time, as the
        # web application calls it.
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1
        started = time.perf_counter()
        for row in X_test[:30]:
            model.predict_proba(row.reshape(1, -1))
        predict_ms = (time.perf_counter() - started) / 30 * 1000
        if hasattr(model, "n_jobs"):
            model.n_jobs = -1

        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        results[name] = {
            "threshold": threshold,
            "calibration": calibration,
            "validation": _scores(y_val, chance_val, threshold),
            "test": _scores(y_test, chance_test, threshold),
            "train": _scores(y_train, chance_train, threshold),
            "params": {**DEFAULT_PARAMS[name], **params.get(name, {})},
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "timing": {"fit_seconds": round(fit_seconds, 3), "predict_ms": round(predict_ms, 2)},
            "cv": {
                m: {
                    "mean": round(float(cv_res[f"test_{m}"].mean()), 4),
                    "std": round(float(cv_res[f"test_{m}"].std()), 4),
                    "folds": [round(float(v), 4) for v in cv_res[f"test_{m}"]],
                }
                for m in cv_scoring
            },
        }
        fitted[name] = model

    # Model choice, on the validation set only.
    rf_f1 = results[RF_NAME]["validation"]["f1"]
    lr_f1 = results[LR_NAME]["validation"]["f1"]
    if rf_f1 - lr_f1 > TIE_MARGIN:
        selected = RF_NAME
        reason = (
            f"Random Forest had the higher F1 on the validation set "
            f"({rf_f1:.3f} against {lr_f1:.3f})."
        )
    elif lr_f1 - rf_f1 > TIE_MARGIN:
        selected = LR_NAME
        reason = (
            f"Logistic Regression had the higher F1 on the validation set "
            f"({lr_f1:.3f} against {rf_f1:.3f})."
        )
    else:
        selected = LR_NAME
        reason = (
            f"The two models were effectively tied on the validation set (F1 {rf_f1:.3f} "
            f"and {lr_f1:.3f}), so the more interpretable Logistic Regression was kept."
        )
    model = fitted[selected]
    calibration = results[selected]["calibration"]
    threshold = results[selected]["threshold"]
    chance_test = chances[selected]

    # Is the gap between the two models more than noise? McNemar's exact test
    # on the test records where exactly one of them was right.
    rf_only = int((correct[RF_NAME] & ~correct[LR_NAME]).sum())
    lr_only = int((~correct[RF_NAME] & correct[LR_NAME]).sum())
    mcnemar_p = (
        float(stats.binomtest(rf_only, rf_only + lr_only, 0.5).pvalue)
        if rf_only + lr_only else 1.0
    )
    comparison = {
        "rf_only_correct": rf_only,
        "lr_only_correct": lr_only,
        "p_value": round(mcnemar_p, 4),
        "significant": bool(mcnemar_p < 0.05),
    }

    # Majority-class baseline: what "chance" looks like on this data.
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    dummy_pred = dummy.predict(X_test)
    baseline = {
        "accuracy": round(float(accuracy_score(y_test, dummy_pred)), 4),
        "f1": round(float(f1_score(y_test, dummy_pred, zero_division=0)), 4),
        "pr_auc": round(float(y_test.mean()), 4),
    }

    # Calibration check and risk bands, on the test set.
    raw_test = model.predict_proba(X_test)[:, 1]
    reliability = []
    for lo, hi in [(0, .05), (.05, .2), (.2, .35), (.35, .5), (.5, .7), (.7, .9), (.9, 1.01)]:
        mask = (chance_test >= lo) & (chance_test < hi)
        if mask.any():
            reliability.append({
                "range": f"{round(lo * 100)} to {min(round(hi * 100), 100)}%",
                "n": int(mask.sum()),
                "predicted": round(float(chance_test[mask].mean()), 4),
                "observed": round(float(y_test[mask].mean()), 4),
            })
    test_bands = np.array([band_for(c, threshold) for c in chance_test])
    bands = []
    for band in ("Low", "Medium", "High"):
        mask = test_bands == band
        bands.append({
            "band": band,
            "n": int(mask.sum()),
            "share": round(float(mask.mean()), 4),
            "observed": round(float(y_test[mask].mean()), 4) if mask.any() else None,
        })
    calibration_report = {
        **calibration,
        "brier_raw": round(float(brier_score_loss(y_test, raw_test)), 4),
        "brier_calibrated": round(float(brier_score_loss(y_test, chance_test)), 4),
        "flag_from": threshold,
        "high_from": HIGH_FROM,
        "reliability": reliability,
        "bands": bands,
    }
    feature_ranges = {
        f: [round(float(X_train[:, i].min()), 2), round(float(X_train[:, i].max()), 2)]
        for i, f in enumerate(FEATURES)
    }

    # Which indicators the deployed model leans on.
    perm = permutation_importance(
        model, X_test, y_test, scoring="average_precision", n_repeats=10, random_state=SEED
    )
    total = perm.importances_mean.clip(min=0).sum() or 1.0
    importance = [
        {
            "feature": f,
            "label": FEATURE_LABELS[f],
            "share": round(float(max(perm.importances_mean[i], 0) / total), 4),
            "drop": round(float(perm.importances_mean[i]), 4),
        }
        for i, f in enumerate(FEATURES)
    ]

    # Hypothesis test (section 1.5).
    indicator_tests = []
    for i, f in enumerate(FEATURES):
        r, p = stats.pointbiserialr(y, X[:, i])
        indicator_tests.append(
            {
                "feature": f,
                "label": FEATURE_LABELS[f],
                "r": round(float(r), 4),
                "p_value": float(p),
                "significant": bool(p < 0.05),
            }
        )
    light = (
        _candidates(params)[RF_NAME].set_params(n_estimators=40)
        if selected == RF_NAME
        else _candidates(params)[LR_NAME]
    )
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(y_train), size=min(len(y_train), 1500), replace=False)
    score, perm_scores, p_value = permutation_test_score(
        light, X_train[idx], y_train[idx], scoring="balanced_accuracy",
        cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
        n_permutations=permutations, random_state=SEED,
    )
    hypothesis = {
        "indicators": indicator_tests,
        "permutation": {
            "score": round(float(score), 4),
            "shuffled_mean": round(float(perm_scores.mean()), 4),
            "p_value": round(float(p_value), 4),
            "n_permutations": int(permutations),
        },
        "reject_null": bool(p_value < 0.05 and all(t["significant"] for t in indicator_tests)),
    }

    curve = _learning_curve(model, X_train, y_train, g_train)

    trained_at = datetime.now(timezone.utc)
    version = f"{kind}-{trained_at.strftime('%Y%m%d-%H%M')}"
    metrics = {
        "kind": kind,
        "kind_label": KINDS[kind]["label"],
        "version": version,
        "trained_at": trained_at.isoformat(),
        "sklearn_version": sklearn.__version__,
        "seed": SEED,
        "data_file": path.name if not data_file else KINDS[kind]["file"],
        "features": FEATURES,
        "inputs": KINDS[kind]["inputs"],
        "target_definition": KINDS[kind]["target"],
        "data": data_summary,
        "models": results,
        "selected": selected,
        "selection_reason": reason,
        "threshold": threshold,
        "baseline": baseline,
        "comparison": comparison,
        "tuning": tuning,
        "learning_curve": curve,
        "calibration": calibration_report,
        "feature_ranges": feature_ranges,
        "importance": importance,
        "hypothesis": hypothesis,
    }

    if save:
        model_path(kind).parent.mkdir(parents=True, exist_ok=True)
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1
        joblib.dump(
            {
                "model": model,
                "name": selected,
                "kind": kind,
                "version": version,
                "features": FEATURES,
                "base_rate": float(y_train.mean()),
                "calibration": calibration,
                "threshold": threshold,
                "params": params,
                "feature_ranges": feature_ranges,
            },
            model_path(kind),
            compress=3,
        )
        metrics_path(kind).write_text(json.dumps(metrics, indent=2))
    return metrics
