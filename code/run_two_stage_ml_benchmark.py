from __future__ import annotations

import csv
import datetime as dt
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - handled in report
    XGBClassifier = None

try:
    from biotorch.layers.fa import Linear as BioTorchFALinear
except Exception:  # pragma: no cover - handled in report
    BioTorchFALinear = None

import run_two_stage_positive_preserving_model as pp


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"
OUT_DIR = PROCESSED_DIR / "two_stage_benchmark"

SOURCE_STAGE1 = PROCESSED_DIR / "two_stage_positive_preserving" / "stage1_public_negative_full_dataset.csv"
SOURCE_STAGE2 = PROCESSED_DIR / "two_stage_positive_preserving" / "stage2_cvd_multilabel_dataset.csv"

SEED = 20260423
TEST_FRACTION = 0.20
MAIN_LABELS = pp.MAIN_LABELS
DIRECT_LABELS = pp.DIRECT_LABELS
INDIRECT_LABELS = pp.INDIRECT_LABELS
AA20 = pp.AA20
BIOTORCH_MODEL_NAME = "BioTorch_FA_MLP"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def canonical(seq: str) -> bool:
    return bool(seq) and set(seq) <= AA20


def multilabel_signature(row: dict[str, object]) -> str:
    labels = [label for label in MAIN_LABELS if int(row.get(label, 0) or 0)]
    return "|".join(labels) if labels else "none"


def load_stage1_rows() -> list[dict[str, object]]:
    rows = []
    seen = set()
    for row in read_csv(SOURCE_STAGE1):
        seq = str(row["sequence_clean"]).strip().upper()
        if seq in seen:
            raise ValueError(f"Duplicate Stage 1 sequence: {seq}")
        seen.add(seq)
        if not canonical(seq):
            raise ValueError(f"Noncanonical Stage 1 sequence: {seq}")
        out: dict[str, object] = dict(row)
        out["sequence_clean"] = seq
        out["length_calc"] = int(row["length_calc"])
        out["starts_with_M"] = int(row.get("starts_with_M", "0") or 0)
        out["is_cvd_peptide"] = int(row["is_cvd_peptide"])
        for label in MAIN_LABELS:
            out[label] = int(row.get(label, "0") or 0)
        rows.append(out)
    return sorted(rows, key=lambda item: str(item["sequence_clean"]))


def load_stage2_rows() -> list[dict[str, object]]:
    rows = []
    seen = set()
    for row in read_csv(SOURCE_STAGE2):
        seq = str(row["sequence_clean"]).strip().upper()
        if seq in seen:
            raise ValueError(f"Duplicate Stage 2 sequence: {seq}")
        seen.add(seq)
        if not canonical(seq):
            raise ValueError(f"Noncanonical Stage 2 sequence: {seq}")
        label_count = sum(int(row.get(label, "0") or 0) for label in MAIN_LABELS)
        if label_count == 0:
            raise ValueError(f"Zero-label Stage 2 sequence: {seq}")
        out: dict[str, object] = dict(row)
        out["sequence_clean"] = seq
        out["length_calc"] = int(row["length_calc"])
        out["starts_with_M"] = int(row.get("starts_with_M", "0") or 0)
        out["is_cvd_peptide"] = 1
        out["main_label_count"] = label_count
        out["multilabel_signature"] = multilabel_signature(out)
        for label in MAIN_LABELS:
            out[label] = int(row.get(label, "0") or 0)
        rows.append(out)
    return sorted(rows, key=lambda item: str(item["sequence_clean"]))


def stratified_indices(
    rows: list[dict[str, object]],
    strata: list[str],
    test_fraction: float,
    seed: int,
    exact_test_n: int | None = None,
) -> tuple[set[int], set[int]]:
    rng = random.Random(seed)
    by_stratum: dict[str, list[int]] = defaultdict(list)
    for idx, stratum in enumerate(strata):
        by_stratum[stratum].append(idx)

    test: set[int] = set()
    train: set[int] = set()
    rare: list[int] = []
    for stratum, idxs in by_stratum.items():
        idxs = list(idxs)
        rng.shuffle(idxs)
        if len(idxs) >= 5:
            n_test = max(1, round(len(idxs) * test_fraction))
            test.update(idxs[:n_test])
            train.update(idxs[n_test:])
        else:
            rare.extend(idxs)

    rng.shuffle(rare)
    target_test_n = exact_test_n if exact_test_n is not None else round(len(rows) * test_fraction)
    for idx in rare:
        if len(test) < target_test_n:
            test.add(idx)
        else:
            train.add(idx)

    # Adjust exact size without touching rows already needed for rare label coverage.
    all_indices = set(range(len(rows)))
    train.update(all_indices - test)
    if exact_test_n is not None:
        if len(test) > exact_test_n:
            extras = list(test)
            rng.shuffle(extras)
            for idx in extras[: len(test) - exact_test_n]:
                test.remove(idx)
                train.add(idx)
        elif len(test) < exact_test_n:
            candidates = list(train)
            rng.shuffle(candidates)
            for idx in candidates[: exact_test_n - len(test)]:
                train.remove(idx)
                test.add(idx)
    return train, test


def build_splits(
    stage1_rows: list[dict[str, object]],
    stage2_rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    stage2_by_seq = {str(row["sequence_clean"]): row for row in stage2_rows}
    positives = [row for row in stage1_rows if int(row["is_cvd_peptide"]) == 1]
    negatives = [row for row in stage1_rows if int(row["is_cvd_peptide"]) == 0]

    positive_strata = []
    for row in positives:
        seq = str(row["sequence_clean"])
        if seq in stage2_by_seq:
            positive_strata.append(f"stage2::{stage2_by_seq[seq]['multilabel_signature']}")
        else:
            positive_strata.append("stage1_only_no_main_stage2_label")
    pos_train_idx, pos_test_idx = stratified_indices(positives, positive_strata, TEST_FRACTION, SEED)

    negative_strata = [f"len::{row['length_calc']}" for row in negatives]
    neg_test_n = len(pos_test_idx)
    neg_train_idx, neg_test_idx = stratified_indices(negatives, negative_strata, TEST_FRACTION, SEED + 1, exact_test_n=neg_test_n)

    stage1_train: list[dict[str, object]] = []
    stage1_test: list[dict[str, object]] = []
    positive_split_lookup: dict[str, str] = {}
    for idx, row in enumerate(positives):
        out = dict(row)
        split = "test" if idx in pos_test_idx else "train"
        out["benchmark_split"] = split
        positive_split_lookup[str(out["sequence_clean"])] = split
        (stage1_test if split == "test" else stage1_train).append(out)
    for idx, row in enumerate(negatives):
        out = dict(row)
        split = "test" if idx in neg_test_idx else "train"
        out["benchmark_split"] = split
        (stage1_test if split == "test" else stage1_train).append(out)

    stage2_train = []
    stage2_test = []
    for row in stage2_rows:
        seq = str(row["sequence_clean"])
        split = positive_split_lookup[seq]
        out = dict(row)
        out["benchmark_split"] = split
        (stage2_test if split == "test" else stage2_train).append(out)

    return (
        sorted(stage1_train, key=lambda item: str(item["sequence_clean"])),
        sorted(stage1_test, key=lambda item: str(item["sequence_clean"])),
        sorted(stage2_train, key=lambda item: str(item["sequence_clean"])),
        sorted(stage2_test, key=lambda item: str(item["sequence_clean"])),
    )


def stage1_fields() -> list[str]:
    return [
        "sequence_clean",
        "length_calc",
        "length_group",
        "benchmark_split",
        "is_cvd_peptide",
        "class_label",
        "sample_role",
        "starts_with_M",
        "positive_activity_labels",
        "main_label_count",
        "activity_labels",
        "source_dbs",
        "evidence_count",
        "deduplication_method",
        "cdhit_identity",
        "cdhit_cluster_size",
        "negative_selection_method",
        "filled_positive_length",
        "negative_source_dbs",
        "negative_activity_labels",
        "negative_source_ids",
        "negative_source_urls",
        "negative_source_pages",
        "negative_citation_urls",
        "negative_source_files",
        "negative_evidence_rows",
    ] + MAIN_LABELS


def stage2_fields() -> list[str]:
    return [
        "sequence_clean",
        "length_calc",
        "length_group",
        "benchmark_split",
        "sample_role",
        "starts_with_M",
        "positive_activity_labels",
        "activity_labels",
        "main_label_count",
        "multilabel_signature",
        "source_dbs",
        "source_ids",
        "evidence_count",
        "deduplication_method",
        "cdhit_identity",
        "cdhit_cluster_size",
    ] + MAIN_LABELS


def build_feature_data(
    train_rows: list[dict[str, object]],
    test_rows: list[dict[str, object]],
) -> tuple[np.ndarray, np.ndarray, list[str], StandardScaler]:
    X_train_raw, feature_names = pp.build_feature_matrix(train_rows)
    X_test_raw, test_feature_names = pp.build_feature_matrix(test_rows)
    if feature_names != test_feature_names:
        raise RuntimeError("Train/test feature manifests differ.")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)
    return X_train, X_test, feature_names, scaler


def classifier_specs(stage: str) -> list[tuple[str, object]]:
    if stage == "stage1":
        specs: list[tuple[str, object]] = [
            (
                "LR",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=SEED,
                ),
            ),
            (
                "SVM",
                LinearSVC(class_weight="balanced", max_iter=10000, random_state=SEED),
            ),
            (
                "RF",
                RandomForestClassifier(
                    n_estimators=400,
                    class_weight="balanced_subsample",
                    random_state=SEED,
                    n_jobs=-1,
                    min_samples_leaf=1,
                ),
            ),
            (
                "KNN",
                KNeighborsClassifier(n_neighbors=7, weights="distance", metric="minkowski", p=2),
            ),
        ]
        if XGBClassifier is not None:
            specs.append(
                (
                    "XGBoost",
                    XGBClassifier(
                        n_estimators=350,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=SEED,
                        n_jobs=-1,
                        tree_method="hist",
                    ),
                )
            )
        return specs

    specs = [
        (
            "LR",
            OneVsRestClassifier(
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=SEED,
                )
            ),
        ),
        (
            "SVM",
            OneVsRestClassifier(LinearSVC(class_weight="balanced", max_iter=10000, random_state=SEED)),
        ),
        (
            "RF",
            OneVsRestClassifier(
                RandomForestClassifier(
                    n_estimators=400,
                    class_weight="balanced_subsample",
                    random_state=SEED,
                    n_jobs=-1,
                    min_samples_leaf=1,
                )
            ),
        ),
        (
            "KNN",
            OneVsRestClassifier(KNeighborsClassifier(n_neighbors=7, weights="distance", metric="minkowski", p=2)),
        ),
    ]
    if XGBClassifier is not None:
        specs.append(
            (
                "XGBoost",
                OneVsRestClassifier(
                    XGBClassifier(
                        n_estimators=350,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=SEED,
                        n_jobs=-1,
                        tree_method="hist",
                    )
                ),
            )
        )
    return specs


class BioTorchMLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128, dropout: float = 0.15) -> None:
        super().__init__()
        if BioTorchFALinear is None:
            raise RuntimeError("BioTorch FA Linear layer is not available.")
        self.net = nn.Sequential(
            BioTorchFALinear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            BioTorchFALinear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def set_torch_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(False)


def train_biotorch_binary(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    epochs: int = 120,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, object]]]:
    if BioTorchFALinear is None:
        raise RuntimeError("BioTorch is not available.")
    set_torch_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BioTorchMLP(X_train.shape[1], 1).to(device)
    pos = max(float(np.sum(y_train == 1)), 1.0)
    neg = max(float(np.sum(y_train == 0)), 1.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    logs = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(xb)
            total += len(xb)
        if epoch in {1, 5, 10, 20, 40, 80, epochs}:
            logs.append({"stage": "stage1", "model": BIOTORCH_MODEL_NAME, "epoch": epoch, "train_loss": round(total_loss / total, 6)})
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_test, dtype=torch.float32, device=device)).cpu().numpy().reshape(-1)
    scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -35, 35)))
    pred = (scores >= 0.5).astype(int)
    return scores, pred, logs


def train_biotorch_multilabel(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    epochs: int = 140,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, object]]]:
    if BioTorchFALinear is None:
        raise RuntimeError("BioTorch is not available.")
    set_torch_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BioTorchMLP(X_train.shape[1], y_train.shape[1]).to(device)
    positives = np.maximum(y_train.sum(axis=0), 1.0)
    negatives = np.maximum(y_train.shape[0] - y_train.sum(axis=0), 1.0)
    pos_weight = torch.tensor(negatives / positives, dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    logs = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(xb)
            total += len(xb)
        if epoch in {1, 5, 10, 20, 40, 80, 120, epochs}:
            logs.append({"stage": "stage2", "model": BIOTORCH_MODEL_NAME, "epoch": epoch, "train_loss": round(total_loss / total, 6)})
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_test, dtype=torch.float32, device=device)).cpu().numpy()
    scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -35, 35)))
    pred = (scores >= 0.5).astype(int)
    return scores, pred, logs


def decision_scores(model: object, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X)
        if isinstance(prob, list):
            return np.vstack([item[:, 1] for item in prob]).T
        prob_arr = np.asarray(prob)
        if prob_arr.ndim == 2 and prob_arr.shape[1] == 2:
            return prob_arr[:, 1]
        return prob_arr
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X))
    return np.asarray(model.predict(X), dtype=float)


def threshold_predictions(model_name: str, scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores)
    if model_name == "SVM":
        return (scores >= 0).astype(int)
    return (scores >= 0.5).astype(int)


def safe_roc_auc(y_true: np.ndarray, scores: np.ndarray, average: str | None = None) -> float:
    try:
        if average is None:
            return float(roc_auc_score(y_true, scores))
        return float(roc_auc_score(y_true, scores, average=average))
    except ValueError:
        return float("nan")


def safe_average_precision(y_true: np.ndarray, scores: np.ndarray, average: str | None = None) -> float:
    try:
        if average is None:
            return float(average_precision_score(y_true, scores))
        return float(average_precision_score(y_true, scores, average=average))
    except ValueError:
        return float("nan")


def fmt(value: float | int | str) -> object:
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return round(value, 6)
    return value


def run_stage1_models(
    train_rows: list[dict[str, object]],
    test_rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[str]]:
    X_train, X_test, feature_names, _scaler = build_feature_data(train_rows, test_rows)
    y_train = np.asarray([int(row["is_cvd_peptide"]) for row in train_rows], dtype=int)
    y_test = np.asarray([int(row["is_cvd_peptide"]) for row in test_rows], dtype=int)
    metrics = []
    predictions = []
    for model_name, model in classifier_specs("stage1"):
        model.fit(X_train, y_train)
        scores = decision_scores(model, X_test)
        pred = threshold_predictions(model_name, scores)
        metrics.append(
            {
                "stage": "stage1",
                "model": model_name,
                "test_size": len(test_rows),
                "test_positive": int(np.sum(y_test == 1)),
                "test_negative": int(np.sum(y_test == 0)),
                "accuracy": fmt(float(accuracy_score(y_test, pred))),
                "balanced_accuracy": fmt(float(balanced_accuracy_score(y_test, pred))),
                "precision": fmt(float(precision_score(y_test, pred, zero_division=0))),
                "recall": fmt(float(recall_score(y_test, pred, zero_division=0))),
                "f1": fmt(float(f1_score(y_test, pred, zero_division=0))),
                "auroc": fmt(safe_roc_auc(y_test, scores)),
                "auprc": fmt(safe_average_precision(y_test, scores)),
                "tp": int(np.sum((y_test == 1) & (pred == 1))),
                "tn": int(np.sum((y_test == 0) & (pred == 0))),
                "fp": int(np.sum((y_test == 0) & (pred == 1))),
                "fn": int(np.sum((y_test == 1) & (pred == 0))),
            }
        )
        for row, score, pred_value in zip(test_rows, np.asarray(scores).tolist(), pred.tolist()):
            predictions.append(
                {
                    "stage": "stage1",
                    "model": model_name,
                    "sequence_clean": row["sequence_clean"],
                    "true_is_cvd_peptide": int(row["is_cvd_peptide"]),
                    "score_is_cvd_peptide": fmt(float(score)),
                    "pred_is_cvd_peptide": int(pred_value),
                }
            )
    return metrics, predictions, feature_names


def run_stage2_models(
    train_rows: list[dict[str, object]],
    test_rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], list[str]]:
    X_train, X_test, feature_names, _scaler = build_feature_data(train_rows, test_rows)
    y_train = np.asarray([[int(row[label]) for label in MAIN_LABELS] for row in train_rows], dtype=int)
    y_test = np.asarray([[int(row[label]) for label in MAIN_LABELS] for row in test_rows], dtype=int)
    summary_rows = []
    label_rows = []
    prediction_rows = []
    for model_name, model in classifier_specs("stage2"):
        model.fit(X_train, y_train)
        scores = decision_scores(model, X_test)
        if scores.ndim == 1:
            scores = scores.reshape(-1, 1)
        pred = threshold_predictions(model_name, scores)
        summary_rows.append(
            {
                "stage": "stage2",
                "model": model_name,
                "test_size": len(test_rows),
                "labels": len(MAIN_LABELS),
                "subset_accuracy": fmt(float(accuracy_score(y_test, pred))),
                "hamming_accuracy": fmt(1.0 - float(hamming_loss(y_test, pred))),
                "micro_f1": fmt(float(f1_score(y_test, pred, average="micro", zero_division=0))),
                "macro_f1": fmt(float(f1_score(y_test, pred, average="macro", zero_division=0))),
                "micro_auroc": fmt(safe_roc_auc(y_test, scores, average="micro")),
                "macro_auroc": fmt(safe_roc_auc(y_test, scores, average="macro")),
                "micro_auprc": fmt(safe_average_precision(y_test, scores, average="micro")),
                "macro_auprc": fmt(safe_average_precision(y_test, scores, average="macro")),
            }
        )
        for li, label in enumerate(MAIN_LABELS):
            y_label = y_test[:, li]
            pred_label = pred[:, li]
            score_label = scores[:, li]
            label_rows.append(
                {
                    "stage": "stage2",
                    "model": model_name,
                    "label": label,
                    "test_positive": int(np.sum(y_label == 1)),
                    "test_negative": int(np.sum(y_label == 0)),
                    "accuracy": fmt(float(accuracy_score(y_label, pred_label))),
                    "balanced_accuracy": fmt(float(balanced_accuracy_score(y_label, pred_label))),
                    "precision": fmt(float(precision_score(y_label, pred_label, zero_division=0))),
                    "recall": fmt(float(recall_score(y_label, pred_label, zero_division=0))),
                    "f1": fmt(float(f1_score(y_label, pred_label, zero_division=0))),
                    "auroc": fmt(safe_roc_auc(y_label, score_label)),
                    "auprc": fmt(safe_average_precision(y_label, score_label)),
                }
            )
        for row_idx, row in enumerate(test_rows):
            pred_row = {
                "stage": "stage2",
                "model": model_name,
                "sequence_clean": row["sequence_clean"],
            }
            for li, label in enumerate(MAIN_LABELS):
                pred_row[f"true_{label}"] = int(y_test[row_idx, li])
                pred_row[f"score_{label}"] = fmt(float(scores[row_idx, li]))
                pred_row[f"pred_{label}"] = int(pred[row_idx, li])
            prediction_rows.append(pred_row)
    return summary_rows, label_rows, prediction_rows, feature_names


def split_integrity(
    stage1_train: list[dict[str, object]],
    stage1_test: list[dict[str, object]],
    stage2_train: list[dict[str, object]],
    stage2_test: list[dict[str, object]],
) -> dict[str, object]:
    s1_train = {str(row["sequence_clean"]) for row in stage1_train}
    s1_test = {str(row["sequence_clean"]) for row in stage1_test}
    s2_train = {str(row["sequence_clean"]) for row in stage2_train}
    s2_test = {str(row["sequence_clean"]) for row in stage2_test}
    s1_pos = {str(row["sequence_clean"]) for row in stage1_train + stage1_test if int(row["is_cvd_peptide"]) == 1}
    s1_neg = {str(row["sequence_clean"]) for row in stage1_train + stage1_test if int(row["is_cvd_peptide"]) == 0}
    return {
        "stage1_train_rows": len(stage1_train),
        "stage1_test_rows": len(stage1_test),
        "stage2_train_rows": len(stage2_train),
        "stage2_test_rows": len(stage2_test),
        "stage1_train_test_overlap": len(s1_train & s1_test),
        "stage2_train_test_overlap": len(s2_train & s2_test),
        "stage1_positive_negative_overlap": len(s1_pos & s1_neg),
        "stage2_test_in_stage1_train": len(s2_test & s1_train),
        "stage2_train_in_stage1_test": len(s2_train & s1_test),
        "stage2_sequences_not_in_stage1_positive_pool": len((s2_train | s2_test) - s1_pos),
        "stage1_train_duplicates": len(stage1_train) - len(s1_train),
        "stage1_test_duplicates": len(stage1_test) - len(s1_test),
        "stage2_train_duplicates": len(stage2_train) - len(s2_train),
        "stage2_test_duplicates": len(stage2_test) - len(s2_test),
        "stage1_train_noncanonical": sum(1 for row in stage1_train if not canonical(str(row["sequence_clean"]))),
        "stage1_test_noncanonical": sum(1 for row in stage1_test if not canonical(str(row["sequence_clean"]))),
        "stage2_train_noncanonical": sum(1 for row in stage2_train if not canonical(str(row["sequence_clean"]))),
        "stage2_test_noncanonical": sum(1 for row in stage2_test if not canonical(str(row["sequence_clean"]))),
    }


def distribution_rows(stage1_train, stage1_test, stage2_train, stage2_test) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    stage1_rows = []
    for split_name, rows in [("train", stage1_train), ("test", stage1_test)]:
        counts = Counter(int(row["is_cvd_peptide"]) for row in rows)
        stage1_rows.append(
            {
                "stage": "stage1",
                "split": split_name,
                "rows": len(rows),
                "positive": counts.get(1, 0),
                "negative": counts.get(0, 0),
                "positive_fraction": fmt(counts.get(1, 0) / len(rows)),
            }
        )
    stage2_rows = []
    for label in MAIN_LABELS:
        train_pos = sum(int(row[label]) for row in stage2_train)
        test_pos = sum(int(row[label]) for row in stage2_test)
        stage2_rows.append(
            {
                "stage": "stage2",
                "label": label,
                "train_positive": train_pos,
                "test_positive": test_pos,
                "total_positive": train_pos + test_pos,
                "train_prevalence": fmt(train_pos / len(stage2_train)),
                "test_prevalence": fmt(test_pos / len(stage2_test)),
            }
        )
    return stage1_rows, stage2_rows


def write_feature_manifest(feature_names: list[str]) -> None:
    rows = pp.feature_manifest(feature_names, "two_stage_benchmark")
    write_csv(
        OUT_DIR / "feature_manifest.csv",
        rows,
        ["stage", "feature_index", "feature_name", "feature_group"],
    )


def write_report(
    integrity: dict[str, object],
    stage1_distribution: list[dict[str, object]],
    stage2_distribution: list[dict[str, object]],
    stage1_metrics: list[dict[str, object]],
    stage2_summary: list[dict[str, object]],
    stage2_label_metrics: list[dict[str, object]],
    environment_info: dict[str, object],
) -> None:
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    s1_dist_lines = "\n".join(
        f"| {row['split']} | {row['rows']} | {row['positive']} | {row['negative']} | {row['positive_fraction']} |"
        for row in stage1_distribution
    )
    s2_dist_lines = "\n".join(
        f"| {row['label']} | {row['train_positive']} | {row['test_positive']} | {row['total_positive']} | {row['train_prevalence']} | {row['test_prevalence']} |"
        for row in stage2_distribution
    )
    s1_metric_lines = "\n".join(
        f"| {row['model']} | {row['accuracy']} | {row['balanced_accuracy']} | {row['auroc']} | {row['auprc']} | {row['f1']} | {row['precision']} | {row['recall']} |"
        for row in stage1_metrics
    )
    s2_summary_lines = "\n".join(
        f"| {row['model']} | {row['subset_accuracy']} | {row['hamming_accuracy']} | {row['micro_auroc']} | {row['micro_auprc']} | {row['micro_f1']} | {row['macro_f1']} |"
        for row in stage2_summary
    )
    s2_label_lines = "\n".join(
        f"| {row['model']} | {row['label']} | {row['test_positive']} | {row['accuracy']} | {row['balanced_accuracy']} | {row['auroc']} | {row['auprc']} | {row['f1']} |"
        for row in stage2_label_metrics
    )
    report = f"""# Two-Stage Baseline Benchmark

Generated: {now}

## Files

- Stage 1 train: `data/processed/two_stage_benchmark/stage1_train.csv`
- Stage 1 test: `data/processed/two_stage_benchmark/stage1_test.csv`
- Stage 2 train: `data/processed/two_stage_benchmark/stage2_train.csv`
- Stage 2 test: `data/processed/two_stage_benchmark/stage2_test.csv`
- Split integrity: `data/processed/two_stage_benchmark/split_integrity.json`
- Stage 1 metrics: `data/processed/two_stage_benchmark/stage1_baseline_metrics.csv`
- Stage 2 summary metrics: `data/processed/two_stage_benchmark/stage2_baseline_summary_metrics.csv`
- Stage 2 label metrics: `data/processed/two_stage_benchmark/stage2_baseline_label_metrics.csv`

## Split Rules

- Test sets are assigned before any baseline model training.
- Split unit is exact `sequence_clean`.
- Stage 2 split inherits the Stage 1 positive split. Therefore, Stage 2 test sequences are also Stage 1 test positives and cannot enter Stage 1 training.
- Feature scaling is fitted on the corresponding training split only and applied to test.
- No source/evidence/source ID/URL fields are used as features.
- Models: Logistic Regression (LR), linear SVM, Random Forest (RF), K-Nearest Neighbors (KNN), and XGBoost.

## Runtime

- Python executable: `{environment_info['python_executable']}`
- Python version: `{environment_info['python_version']}`
- Torch version: `{environment_info['torch_version']}`
- CUDA available: {environment_info['cuda_available']}
- scikit-learn version: `{environment_info['sklearn_version']}`
- XGBoost version: `{environment_info['xgboost_version']}`

## Leakage Checks

| Check | Value |
| --- | ---: |
| Stage 1 train/test overlap | {integrity['stage1_train_test_overlap']} |
| Stage 2 train/test overlap | {integrity['stage2_train_test_overlap']} |
| Stage 1 positive/negative exact overlap | {integrity['stage1_positive_negative_overlap']} |
| Stage 2 test in Stage 1 train | {integrity['stage2_test_in_stage1_train']} |
| Stage 2 train in Stage 1 test | {integrity['stage2_train_in_stage1_test']} |
| Stage 2 sequences missing from Stage 1 positive pool | {integrity['stage2_sequences_not_in_stage1_positive_pool']} |
| Stage 1 train duplicates | {integrity['stage1_train_duplicates']} |
| Stage 1 test duplicates | {integrity['stage1_test_duplicates']} |
| Stage 2 train duplicates | {integrity['stage2_train_duplicates']} |
| Stage 2 test duplicates | {integrity['stage2_test_duplicates']} |

## Stage 1 Split Distribution

| Split | Rows | Positives | Negatives | Positive Fraction |
| --- | ---: | ---: | ---: | ---: |
{s1_dist_lines}

## Stage 2 Label Distribution

| Label | Train Positives | Test Positives | Total Positives | Train Prevalence | Test Prevalence |
| --- | ---: | ---: | ---: | ---: | ---: |
{s2_dist_lines}

## Stage 1 Baselines

| Model | Accuracy | Balanced Accuracy | AUROC | AUPRC | F1 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{s1_metric_lines}

## Stage 2 Baselines

For Stage 2, `subset_accuracy` is exact-match multilabel accuracy, while `hamming_accuracy` is label-wise accuracy averaged over the five labels.

| Model | Subset Accuracy | Hamming Accuracy | Micro AUROC | Micro AUPRC | Micro F1 | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{s2_summary_lines}

## Stage 2 Label-Level Metrics

| Model | Label | Test Positives | Accuracy | Balanced Accuracy | AUROC | AUPRC | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{s2_label_lines}
"""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "two_stage_baseline_benchmark.md").write_text(report, encoding="utf-8")


def validate_or_raise(integrity: dict[str, object]) -> None:
    required_zero = [
        "stage1_train_test_overlap",
        "stage2_train_test_overlap",
        "stage1_positive_negative_overlap",
        "stage2_test_in_stage1_train",
        "stage2_train_in_stage1_test",
        "stage2_sequences_not_in_stage1_positive_pool",
        "stage1_train_duplicates",
        "stage1_test_duplicates",
        "stage2_train_duplicates",
        "stage2_test_duplicates",
        "stage1_train_noncanonical",
        "stage1_test_noncanonical",
        "stage2_train_noncanonical",
        "stage2_test_noncanonical",
    ]
    failures = {key: integrity[key] for key in required_zero if int(integrity[key]) != 0}
    if failures:
        raise RuntimeError(f"Split integrity failed: {failures}")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stage1_rows = load_stage1_rows()
    stage2_rows = load_stage2_rows()
    stage1_train, stage1_test, stage2_train, stage2_test = build_splits(stage1_rows, stage2_rows)
    integrity = split_integrity(stage1_train, stage1_test, stage2_train, stage2_test)
    validate_or_raise(integrity)

    write_csv(OUT_DIR / "stage1_train.csv", stage1_train, stage1_fields())
    write_csv(OUT_DIR / "stage1_test.csv", stage1_test, stage1_fields())
    write_csv(OUT_DIR / "stage2_train.csv", stage2_train, stage2_fields())
    write_csv(OUT_DIR / "stage2_test.csv", stage2_test, stage2_fields())

    stage1_distribution, stage2_distribution = distribution_rows(stage1_train, stage1_test, stage2_train, stage2_test)
    write_csv(
        OUT_DIR / "stage1_split_distribution.csv",
        stage1_distribution,
        ["stage", "split", "rows", "positive", "negative", "positive_fraction"],
    )
    write_csv(
        OUT_DIR / "stage2_label_distribution.csv",
        stage2_distribution,
        ["stage", "label", "train_positive", "test_positive", "total_positive", "train_prevalence", "test_prevalence"],
    )
    (OUT_DIR / "split_integrity.json").write_text(json.dumps(integrity, ensure_ascii=False, indent=2), encoding="utf-8")

    stage1_metrics, stage1_predictions, feature_names_stage1 = run_stage1_models(stage1_train, stage1_test)
    stage2_summary, stage2_label_metrics, stage2_predictions, feature_names_stage2 = run_stage2_models(stage2_train, stage2_test)
    if feature_names_stage1 != feature_names_stage2:
        raise RuntimeError("Stage 1 and Stage 2 feature manifests differ.")
    write_feature_manifest(feature_names_stage1)
    import sklearn
    import torch

    environment_info = {
        "python_executable": sys.executable,
        "python_version": sys.version.replace("\n", " "),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "sklearn_version": sklearn.__version__,
        "xgboost_version": getattr(sys.modules.get("xgboost"), "__version__", "not_imported") if XGBClassifier is not None else "not_available",
        "biotorch_python_env_expected": "C:\\Users\\17966\\anaconda3\\envs\\Biotorch\\python.exe",
    }
    (OUT_DIR / "environment_info.json").write_text(json.dumps(environment_info, ensure_ascii=False, indent=2), encoding="utf-8")

    write_csv(
        OUT_DIR / "stage1_baseline_metrics.csv",
        stage1_metrics,
        [
            "stage",
            "model",
            "test_size",
            "test_positive",
            "test_negative",
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
            "auroc",
            "auprc",
            "tp",
            "tn",
            "fp",
            "fn",
        ],
    )
    write_csv(
        OUT_DIR / "stage1_baseline_predictions.csv",
        stage1_predictions,
        ["stage", "model", "sequence_clean", "true_is_cvd_peptide", "score_is_cvd_peptide", "pred_is_cvd_peptide"],
    )
    write_csv(
        OUT_DIR / "stage2_baseline_summary_metrics.csv",
        stage2_summary,
        [
            "stage",
            "model",
            "test_size",
            "labels",
            "subset_accuracy",
            "hamming_accuracy",
            "micro_f1",
            "macro_f1",
            "micro_auroc",
            "macro_auroc",
            "micro_auprc",
            "macro_auprc",
        ],
    )
    write_csv(
        OUT_DIR / "stage2_baseline_label_metrics.csv",
        stage2_label_metrics,
        [
            "stage",
            "model",
            "label",
            "test_positive",
            "test_negative",
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
            "auroc",
            "auprc",
        ],
    )
    prediction_fields = ["stage", "model", "sequence_clean"]
    for label in MAIN_LABELS:
        prediction_fields.extend([f"true_{label}", f"score_{label}", f"pred_{label}"])
    write_csv(OUT_DIR / "stage2_baseline_predictions.csv", stage2_predictions, prediction_fields)

    write_report(
        integrity,
        stage1_distribution,
        stage2_distribution,
        stage1_metrics,
        stage2_summary,
        stage2_label_metrics,
        environment_info,
    )

    print(f"stage1_train={len(stage1_train)} stage1_test={len(stage1_test)}")
    print(f"stage2_train={len(stage2_train)} stage2_test={len(stage2_test)}")
    print(f"models={','.join(row['model'] for row in stage1_metrics)}")
    print(OUT_DIR / "stage1_baseline_metrics.csv")
    print(OUT_DIR / "stage2_baseline_summary_metrics.csv")
    print(REPORT_DIR / "two_stage_baseline_benchmark.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
