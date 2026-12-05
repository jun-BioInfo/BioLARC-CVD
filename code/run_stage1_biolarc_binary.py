from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_two_stage_ml_benchmark as bench  # noqa: E402
import run_two_stage_positive_preserving_model as pp  # noqa: E402


OUT_DIR = ROOT / "data" / "processed" / "stage1_biolarc"
REPORT_DIR = ROOT / "reports"
TRAIN_CSV = ROOT / "data" / "processed" / "two_stage_benchmark" / "stage1_train.csv"
TEST_CSV = ROOT / "data" / "processed" / "two_stage_benchmark" / "stage1_test.csv"
SEED = 20260427
BASE_MODELS = ["LR", "SVM", "KNN", "RF", "XGBoost"]
MODEL_NAME = "BioLARC_CVD_binary"


def read_rows(path: Path) -> list[dict[str, object]]:
    return bench.read_csv(path)


def raw_features(rows: list[dict[str, object]]) -> tuple[np.ndarray, list[str]]:
    X, names = pp.build_feature_matrix(rows)
    return np.asarray(X, dtype=float), names


def y_values(rows: list[dict[str, object]]) -> np.ndarray:
    return np.asarray([int(row["is_cvd_peptide"]) for row in rows], dtype=int)


def safe_logit(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if np.nanmin(values) < 0 or np.nanmax(values) > 1:
        values = 1.0 / (1.0 + np.exp(-np.clip(values, -35, 35)))
    values = np.clip(values, 1e-6, 1 - 1e-6)
    return np.log(values / (1 - values))


def context_features(rows: list[dict[str, object]]) -> np.ndarray:
    length = np.asarray([float(row["length_calc"]) for row in rows], dtype=float)
    starts_m = np.asarray([float(row.get("starts_with_M", 0) or 0) for row in rows], dtype=float)
    short = np.asarray([1.0 if str(row.get("length_group", "")) == "short_2_5" else 0.0 for row in rows], dtype=float)
    log_len = np.log1p(length)
    return np.vstack([length, log_len, short, starts_m]).T


def score_matrix(models: list[tuple[str, object]], X: np.ndarray) -> np.ndarray:
    cols = []
    for name, model in models:
        score = bench.decision_scores(model, X)
        score = np.asarray(score, dtype=float).reshape(-1)
        cols.append(score)
    return np.vstack(cols).T


def meta_features(base_scores: np.ndarray, rows: list[dict[str, object]], scaler: StandardScaler | None = None) -> tuple[np.ndarray, StandardScaler]:
    logits = np.vstack([safe_logit(base_scores[:, idx]) for idx in range(base_scores.shape[1])]).T
    xgb_idx = BASE_MODELS.index("XGBoost") if "XGBoost" in BASE_MODELS else 0
    residuals = logits - logits[:, [xgb_idx]]
    context = context_features(rows)
    if scaler is None:
        scaler = StandardScaler()
        context = scaler.fit_transform(context)
    else:
        context = scaler.transform(context)
    return np.hstack([logits, residuals, context]), scaler


def metrics_row(model: str, y: np.ndarray, score: np.ndarray, pred: np.ndarray) -> dict[str, object]:
    return {
        "stage": "stage1",
        "model": model,
        "test_size": int(len(y)),
        "test_positive": int(np.sum(y == 1)),
        "test_negative": int(np.sum(y == 0)),
        "accuracy": round(float(accuracy_score(y, pred)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 6),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 6),
        "mcc": round(float(matthews_corrcoef(y, pred)), 6),
        "auroc": round(float(roc_auc_score(y, score)), 6),
        "auprc": round(float(average_precision_score(y, score)), 6),
    }


def length_stratified_metrics(
    rows: list[dict[str, object]],
    y: np.ndarray,
    score: np.ndarray,
    pred: np.ndarray,
) -> list[dict[str, object]]:
    out = []
    length_group = np.asarray([str(row.get("length_group", "")) for row in rows])
    for group in ["short_2_5", "long_6_50"]:
        idx = length_group == group
        if np.sum(idx) == 0:
            continue
        row = metrics_row(MODEL_NAME, y[idx], score[idx], pred[idx])
        row["group"] = group
        out.append(row)
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = read_rows(TRAIN_CSV)
    test_rows = read_rows(TEST_CSV)
    y_train = y_values(train_rows)
    y_test = y_values(test_rows)
    X_train_raw, feature_names = raw_features(train_rows)
    X_test_raw, test_feature_names = raw_features(test_rows)
    if feature_names != test_feature_names:
        raise RuntimeError("Train/test feature names differ.")

    spec_lookup = {name: model for name, model in bench.classifier_specs("stage1") if name in BASE_MODELS}
    missing = [name for name in BASE_MODELS if name not in spec_lookup]
    if missing:
        raise RuntimeError(f"Missing base models: {missing}")
    base_specs = [(name, spec_lookup[name]) for name in BASE_MODELS]

    oof_scores = np.zeros((len(train_rows), len(BASE_MODELS)), dtype=float)
    fold_rows = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (fit_idx, hold_idx) in enumerate(skf.split(X_train_raw, y_train), start=1):
        scaler = StandardScaler()
        X_fit = scaler.fit_transform(X_train_raw[fit_idx])
        X_hold = scaler.transform(X_train_raw[hold_idx])
        for model_idx, (name, estimator) in enumerate(base_specs):
            model = clone(estimator)
            model.fit(X_fit, y_train[fit_idx])
            score = bench.decision_scores(model, X_hold)
            oof_scores[hold_idx, model_idx] = np.asarray(score, dtype=float).reshape(-1)
            fold_rows.append({"fold": fold, "model": name, "holdout_rows": int(len(hold_idx))})

    X_meta_train, context_scaler = meta_features(oof_scores, train_rows)
    meta = LogisticRegression(max_iter=3000, class_weight="balanced", solver="liblinear", random_state=SEED)
    meta.fit(X_meta_train, y_train)

    full_scaler = StandardScaler()
    X_full = full_scaler.fit_transform(X_train_raw)
    X_test = full_scaler.transform(X_test_raw)
    final_models: list[tuple[str, object]] = []
    for name, estimator in base_specs:
        model = clone(estimator)
        model.fit(X_full, y_train)
        final_models.append((name, model))
    test_base_scores = score_matrix(final_models, X_test)
    X_meta_test, _ = meta_features(test_base_scores, test_rows, context_scaler)
    test_score = meta.predict_proba(X_meta_test)[:, 1]
    test_pred = (test_score >= 0.5).astype(int)

    metrics = [metrics_row(MODEL_NAME, y_test, test_score, test_pred)]
    length_metrics = length_stratified_metrics(test_rows, y_test, test_score, test_pred)
    pred_rows = []
    for row, y, score, pred, base_score_row in zip(test_rows, y_test, test_score, test_pred, test_base_scores):
        out: dict[str, object] = {
            "stage": "stage1",
            "model": MODEL_NAME,
            "sequence_clean": row["sequence_clean"],
            "true_is_cvd_peptide": int(y),
            "score_is_cvd_peptide": round(float(score), 6),
            "pred_is_cvd_peptide": int(pred),
        }
        for idx, name in enumerate(BASE_MODELS):
            out[f"base_score_{name}"] = round(float(base_score_row[idx]), 6)
        pred_rows.append(out)

    pd.DataFrame(metrics).to_csv(OUT_DIR / "stage1_biolarc_binary_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(length_metrics).to_csv(OUT_DIR / "stage1_biolarc_length_stratified_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pred_rows).to_csv(OUT_DIR / "stage1_biolarc_binary_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows).to_csv(OUT_DIR / "stage1_biolarc_oof_audit.csv", index=False, encoding="utf-8-sig")
    validation = {
        "model": MODEL_NAME,
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "train_test_overlap": len({row["sequence_clean"] for row in train_rows} & {row["sequence_clean"] for row in test_rows}),
        "oof_folds": 5,
        "base_models": BASE_MODELS,
        "meta_model": "LogisticRegression on OOF base logits/residuals and sequence-derived length context",
        "test_used_for_training": False,
        "feature_source": "sequence-derived benchmark features only; no source/evidence identifiers",
    }
    (OUT_DIR / "stage1_biolarc_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    report = f"""# Stage 1 BioLARC Binary Gate

## Result

| Model | Accuracy | AUROC | AUPRC | F1 | MCC |
| --- | ---: | ---: | ---: | ---: | ---: |
| {MODEL_NAME} | {metrics[0]['accuracy']} | {metrics[0]['auroc']} | {metrics[0]['auprc']} | {metrics[0]['f1']} | {metrics[0]['mcc']} |

## No-Leakage Protocol

- Base learners are trained with 5-fold OOF predictions inside Stage 1 train only.
- The meta-calibrator is fitted only on OOF train predictions.
- Final test predictions are generated after retraining base learners on the full Stage 1 train split.
- Test metadata and source/evidence identifiers are not model inputs.
"""
    (REPORT_DIR / "stage1_biolarc_binary.md").write_text(report, encoding="utf-8")
    print(OUT_DIR / "stage1_biolarc_binary_metrics.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
