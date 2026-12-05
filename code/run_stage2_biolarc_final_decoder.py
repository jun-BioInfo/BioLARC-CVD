from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
OOF_PATH = ROOT / "data" / "processed" / "stage2_fusion" / "oof_base_predictions.csv"
TEST_PATH = ROOT / "data" / "processed" / "stage2_fusion" / "test_base_predictions.csv"
OUT_DIR = ROOT / "data" / "processed" / "stage2_biolarc_final"

LABELS = [
    "ACE_inhibitory",
    "antihypertensive",
    "antioxidant",
    "DPP_IV_inhibitory",
    "antithrombotic_anticoagulant",
]
BASES = [
    "RF_manual",
    "XGBoost_manual",
    "RF_manual_ifeature",
    "XGBoost_manual_ifeature",
    "ESM_finetuned",
]
GRID_C = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.20, 0.50, 1.00]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def safe_logit(values: pd.Series | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return logit(np.clip(arr, 1e-5, 1 - 1e-5))


def make_features(df: pd.DataFrame, label: str) -> np.ndarray:
    score_cols = [f"score_{base}_{label}" for base in BASES]
    parts = [safe_logit(df[col]) for col in score_cols]
    parts.append(np.log1p(pd.to_numeric(df["length_calc"], errors="coerce").to_numpy(dtype=float)))
    parts.append(df["length_group"].astype(str).eq("short_2_5").to_numpy(dtype=float))
    return np.column_stack(parts)


def feature_frame(df: pd.DataFrame, label: str) -> pd.DataFrame:
    values = {f"logit_{base}": safe_logit(df[f"score_{base}_{label}"]) for base in BASES}
    values["log_length"] = np.log1p(pd.to_numeric(df["length_calc"], errors="coerce").to_numpy(dtype=float))
    values["is_short"] = df["length_group"].astype(str).eq("short_2_5").to_numpy(dtype=float)
    return pd.DataFrame(values)


def labels_matrix(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([pd.to_numeric(df[f"true_{label}"], errors="coerce").to_numpy(dtype=int) for label in LABELS])


def fit_decoder(x: np.ndarray, y: np.ndarray, c_value: float) -> object:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c_value, penalty="l2", solver="lbfgs", max_iter=2000),
    )
    model.fit(x, y)
    return model


def score_matrix(df: pd.DataFrame, base: str) -> np.ndarray:
    return np.column_stack([pd.to_numeric(df[f"score_{base}_{label}"], errors="coerce").to_numpy(dtype=float) for label in LABELS])


def threshold_for_f1(y_true: np.ndarray, y_score: np.ndarray) -> float:
    candidates = np.unique(np.quantile(y_score, np.linspace(0.02, 0.98, 97)))
    candidates = np.unique(np.concatenate([[0.5], candidates]))
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in candidates:
        pred = (y_score >= threshold).astype(int)
        value = f1_score(y_true, pred, zero_division=0)
        if value > best_f1:
            best_f1 = value
            best_threshold = float(threshold)
    return best_threshold


def summary_metrics(model: str, group: str, y_true: np.ndarray, y_score: np.ndarray, thresholds: np.ndarray) -> dict[str, float | int | str]:
    y_pred = (y_score >= thresholds.reshape(1, -1)).astype(int)
    return {
        "model": model,
        "group": group,
        "n": int(y_true.shape[0]),
        "positives_total": int(y_true.sum()),
        "micro_auroc": float(roc_auc_score(y_true.ravel(), y_score.ravel())),
        "macro_auroc": float(np.mean([roc_auc_score(y_true[:, i], y_score[:, i]) for i in range(y_true.shape[1])])),
        "micro_auprc": float(average_precision_score(y_true.ravel(), y_score.ravel())),
        "macro_auprc": float(np.mean([average_precision_score(y_true[:, i], y_score[:, i]) for i in range(y_true.shape[1])])),
        "micro_f1": float(f1_score(y_true.ravel(), y_pred.ravel(), zero_division=0)),
        "macro_f1": float(np.mean([f1_score(y_true[:, i], y_pred[:, i], zero_division=0) for i in range(y_true.shape[1])])),
        "subset_accuracy": float(np.mean(np.all(y_true == y_pred, axis=1))),
        "hamming_accuracy": float(np.mean(y_true == y_pred)),
    }


def label_metrics(model: str, y_true: np.ndarray, y_score: np.ndarray, thresholds: np.ndarray) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    y_pred = (y_score >= thresholds.reshape(1, -1)).astype(int)
    for i, label in enumerate(LABELS):
        rows.append(
            {
                "model": model,
                "label": label,
                "test_positive": int(y_true[:, i].sum()),
                "threshold": float(thresholds[i]),
                "auroc": float(roc_auc_score(y_true[:, i], y_score[:, i])),
                "auprc": float(average_precision_score(y_true[:, i], y_score[:, i])),
                "precision": float(precision_score(y_true[:, i], y_pred[:, i], zero_division=0)),
                "recall": float(recall_score(y_true[:, i], y_pred[:, i], zero_division=0)),
                "f1": float(f1_score(y_true[:, i], y_pred[:, i], zero_division=0)),
            }
        )
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    oof = read_csv(OOF_PATH)
    test = read_csv(TEST_PATH)
    y_oof = labels_matrix(oof)
    y_test = labels_matrix(test)

    folds = list(KFold(n_splits=5, shuffle=True, random_state=2026).split(oof))
    search_rows: list[dict[str, float]] = []
    cv_predictions: dict[float, np.ndarray] = {}
    for c_value in GRID_C:
        pred = np.zeros_like(y_oof, dtype=float)
        for train_idx, valid_idx in folds:
            fold_train = oof.iloc[train_idx]
            fold_valid = oof.iloc[valid_idx]
            for label_idx, label in enumerate(LABELS):
                model = fit_decoder(make_features(fold_train, label), y_oof[train_idx, label_idx], c_value)
                pred[valid_idx, label_idx] = model.predict_proba(make_features(fold_valid, label))[:, 1]
        micro = average_precision_score(y_oof.ravel(), pred.ravel())
        macro = np.mean([average_precision_score(y_oof[:, i], pred[:, i]) for i in range(len(LABELS))])
        search_rows.append(
            {
                "C": float(c_value),
                "oof_micro_auprc": float(micro),
                "oof_macro_auprc": float(macro),
                "selection_score": float(0.5 * micro + 0.5 * macro),
            }
        )
        cv_predictions[c_value] = pred

    search = pd.DataFrame(search_rows).sort_values(
        ["selection_score", "oof_micro_auprc", "oof_macro_auprc"], ascending=False
    )
    selected_c = float(search.iloc[0]["C"])
    oof_selected_scores = cv_predictions[selected_c]
    thresholds = np.array([threshold_for_f1(y_oof[:, i], oof_selected_scores[:, i]) for i in range(len(LABELS))])

    test_scores = np.zeros_like(y_test, dtype=float)
    coefficient_rows: list[dict[str, float | str]] = []
    fitted_decoders: dict[str, object] = {}
    for label_idx, label in enumerate(LABELS):
        decoder = fit_decoder(make_features(oof, label), y_oof[:, label_idx], selected_c)
        fitted_decoders[label] = decoder
        test_scores[:, label_idx] = decoder.predict_proba(make_features(test, label))[:, 1]
        lr = decoder.named_steps["logisticregression"]
        feature_names = [f"logit_{base}" for base in BASES] + ["log_length", "is_short"]
        for feature, coef in zip(feature_names, lr.coef_[0]):
            coefficient_rows.append({"label": label, "feature": feature, "coefficient": float(coef)})
        coefficient_rows.append({"label": label, "feature": "intercept", "coefficient": float(lr.intercept_[0])})

    pred_df = test[["sequence_clean", "length_calc", "length_group"]].copy()
    pred_df.insert(0, "model", "BioLARC-CVD")
    for label_idx, label in enumerate(LABELS):
        pred_df[f"true_{label}"] = y_test[:, label_idx]
        pred_df[f"score_{label}"] = test_scores[:, label_idx]
        pred_df[f"pred_{label}"] = (test_scores[:, label_idx] >= thresholds[label_idx]).astype(int)

    summary_rows = []
    label_rows = []
    for base in ["RF_manual_ifeature", "XGBoost_manual_ifeature", "ESM_finetuned"]:
        base_oof_scores = score_matrix(oof, base)
        base_thresholds = np.array([threshold_for_f1(y_oof[:, i], base_oof_scores[:, i]) for i in range(len(LABELS))])
        base_test_scores = score_matrix(test, base)
        summary_rows.append(summary_metrics(base, "all", y_test, base_test_scores, base_thresholds))
        label_rows.extend(label_metrics(base, y_test, base_test_scores, base_thresholds))

    summary_rows.append(summary_metrics("BioLARC-CVD", "all", y_test, test_scores, thresholds))
    label_rows.extend(label_metrics("BioLARC-CVD", y_test, test_scores, thresholds))

    length_rows = []
    for model_name, scores, th in [
        ("ESM_finetuned", score_matrix(test, "ESM_finetuned"), np.array([threshold_for_f1(y_oof[:, i], score_matrix(oof, "ESM_finetuned")[:, i]) for i in range(len(LABELS))])),
        ("BioLARC-CVD", test_scores, thresholds),
    ]:
        for group in ["short_2_5", "long_6_50"]:
            mask = test["length_group"].astype(str).eq(group).to_numpy()
            length_rows.append(summary_metrics(model_name, group, y_test[mask], scores[mask], th))

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "biolarc_final_summary_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(label_rows).to_csv(OUT_DIR / "biolarc_final_label_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(length_rows).to_csv(OUT_DIR / "biolarc_final_length_stratified_metrics.csv", index=False, encoding="utf-8-sig")
    pred_df.to_csv(OUT_DIR / "biolarc_final_test_predictions.csv", index=False, encoding="utf-8-sig")
    search.sort_values("C").to_csv(OUT_DIR / "biolarc_final_cv_search.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(coefficient_rows).to_csv(OUT_DIR / "biolarc_final_decoder_coefficients.csv", index=False, encoding="utf-8-sig")

    weight_rows: list[dict[str, float | int | str]] = []
    for label in LABELS:
        decoder = fitted_decoders[label]
        scaler = decoder.named_steps["standardscaler"]
        lr = decoder.named_steps["logisticregression"]
        feature_names = [f"logit_{base}" for base in BASES] + ["log_length", "is_short"]
        coef = pd.Series(lr.coef_[0], index=feature_names)
        scaled = pd.DataFrame(
            scaler.transform(feature_frame(test, label)[feature_names]),
            columns=feature_names,
        )
        contrib = scaled.mul(coef, axis=1)
        for group_name, mask in {
            "all": np.ones(len(test), dtype=bool),
            "short_2_5": test["length_group"].astype(str).eq("short_2_5").to_numpy(),
            "long_6_50": test["length_group"].astype(str).eq("long_6_50").to_numpy(),
        }.items():
            sub = contrib.loc[mask]
            weight_rows.append(
                {
                    "model": "BioLARC-CVD",
                    "label": label,
                    "group": group_name,
                    "n": int(mask.sum()),
                    "ESM_anchor_weight": float(coef["logit_ESM_finetuned"]),
                    "RF_residual_weight": float(coef[["logit_RF_manual", "logit_RF_manual_ifeature"]].sum()),
                    "XGBoost_residual_weight": float(coef[["logit_XGBoost_manual", "logit_XGBoost_manual_ifeature"]].sum()),
                    "bio_covariate_contribution": float(sub[["log_length", "is_short"]].abs().sum(axis=1).mean()) if len(sub) else 0.0,
                    "label_context_weight": 0.0,
                    "RF_descriptor_contribution": float(sub[["logit_RF_manual", "logit_RF_manual_ifeature"]].abs().sum(axis=1).mean()) if len(sub) else 0.0,
                    "XGBoost_descriptor_contribution": float(sub[["logit_XGBoost_manual", "logit_XGBoost_manual_ifeature"]].abs().sum(axis=1).mean()) if len(sub) else 0.0,
                    "ESM_contribution": float(sub["logit_ESM_finetuned"].abs().mean()) if len(sub) else 0.0,
                }
            )
    pd.DataFrame(weight_rows).to_csv(OUT_DIR / "biolarc_final_weight_analysis.csv", index=False, encoding="utf-8-sig")
    joblib.dump(
        {
            "model_name": "BioLARC-CVD",
            "selected_C": selected_c,
            "labels": LABELS,
            "base_inputs": BASES,
            "feature_names": [f"logit_{base}" for base in BASES] + ["log_length", "is_short"],
            "thresholds": {label: float(thresholds[i]) for i, label in enumerate(LABELS)},
            "decoders": fitted_decoders,
            "input_contract": "Provide calibrated base scores for each BASES x LABELS column, plus length_calc and length_group.",
        },
        OUT_DIR / "biolarc_final_decoders.joblib",
    )
    (OUT_DIR / "biolarc_final_config.json").write_text(
        json.dumps(
            {
                "selected_C": selected_c,
                "selection_rule": "max 0.5*OOF_micro_AUPRC + 0.5*OOF_macro_AUPRC",
                "base_inputs": BASES,
                "labels": LABELS,
                "thresholds": {label: float(thresholds[i]) for i, label in enumerate(LABELS)},
                "test_not_used_for_hyperparameter_selection": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"Selected C={selected_c}")


if __name__ == "__main__":
    main()
