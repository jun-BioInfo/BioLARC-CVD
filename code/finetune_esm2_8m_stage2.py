from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, EsmModel, get_linear_schedule_with_warmup

import run_two_stage_positive_preserving_model as pp


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

TRAIN_CSV = PROCESSED_DIR / "two_stage_benchmark" / "stage2_train.csv"
TEST_CSV = PROCESSED_DIR / "two_stage_benchmark" / "stage2_test.csv"
BASELINE_CSV = PROCESSED_DIR / "two_stage_benchmark" / "stage2_baseline_summary_metrics.csv"
OUT_DIR = PROCESSED_DIR / "esm2_8m_finetune_stage2"

MODEL_NAME = "facebook/esm2_t6_8M_UR50D"
SEED = 20260427
MAIN_LABELS = [
    "ACE_inhibitory",
    "antihypertensive",
    "antioxidant",
    "DPP_IV_inhibitory",
    "antithrombotic_anticoagulant",
]
AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_INDEX = {aa: idx for idx, aa in enumerate(AA_ORDER)}
GROUP5 = {
    "A": "aliphatic",
    "V": "aliphatic",
    "L": "aliphatic",
    "I": "aliphatic",
    "M": "aliphatic",
    "G": "aliphatic",
    "F": "aromatic",
    "Y": "aromatic",
    "W": "aromatic",
    "K": "positive",
    "R": "positive",
    "H": "positive",
    "D": "negative",
    "E": "negative",
    "S": "polar",
    "T": "polar",
    "C": "polar",
    "P": "polar",
    "N": "polar",
    "Q": "polar",
}
GROUP5_ORDER = ["aliphatic", "aromatic", "positive", "negative", "polar"]
CTD_PROPERTIES = {
    "hydrophobicity": ("RKEDQN", "GASTPHY", "CVLIMFW"),
    "normalized_vdw": ("GASCTPD", "NVEQIL", "MHKFRYW"),
    "polarity": ("LIFWCMVY", "PATGS", "HQRKNED"),
    "polarizability": ("GASDT", "CPNVEQIL", "KMHFRYW"),
    "charge": ("KR", "ANCQGHILMFPSTWYV", "DE"),
    "secondary_structure": ("EALMQKRH", "VIYCWFT", "GNPSD"),
    "solvent_accessibility": ("ALFCGIVW", "RKQEND", "MPSTHY"),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_rows(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    for row in read_csv(path):
        seq = str(row["sequence_clean"]).strip().upper()
        if seq in seen:
            raise ValueError(f"Duplicate sequence in {path}: {seq}")
        seen.add(seq)
        out: dict[str, object] = dict(row)
        out["sequence_clean"] = seq
        out["length_calc"] = int(row["length_calc"])
        out["length_group"] = row.get("length_group", "short_2_5" if len(seq) <= 5 else "long_6_50")
        for label in MAIN_LABELS:
            out[label] = int(row.get(label, "0") or 0)
        if sum(int(out[label]) for label in MAIN_LABELS) == 0:
            raise ValueError(f"Zero-label row in {path}: {seq}")
        rows.append(out)
    return rows


def multilabel_signature(row: dict[str, object]) -> str:
    return "|".join(label for label in MAIN_LABELS if int(row[label]))


def aac_features(seq: str) -> tuple[list[float], list[str]]:
    length = len(seq)
    values = [seq.count(aa) / length for aa in AA_ORDER]
    names = [f"ifeature_AAC_{aa}" for aa in AA_ORDER]
    return values, names


def dpc_features(seq: str) -> tuple[list[float], list[str]]:
    values = np.zeros((20, 20), dtype=np.float32)
    denom = max(len(seq) - 1, 1)
    for idx in range(len(seq) - 1):
        values[AA_TO_INDEX[seq[idx]], AA_TO_INDEX[seq[idx + 1]]] += 1.0 / denom
    names = [f"ifeature_DPC_{aa1}{aa2}" for aa1 in AA_ORDER for aa2 in AA_ORDER]
    return values.reshape(-1).tolist(), names


def grouped_features(seq: str) -> tuple[list[float], list[str]]:
    group_indices = {name: idx for idx, name in enumerate(GROUP5_ORDER)}
    length = len(seq)
    gaac = np.zeros(len(GROUP5_ORDER), dtype=np.float32)
    gdpc = np.zeros((len(GROUP5_ORDER), len(GROUP5_ORDER)), dtype=np.float32)
    for aa in seq:
        gaac[group_indices[GROUP5[aa]]] += 1.0 / length
    denom = max(length - 1, 1)
    for idx in range(length - 1):
        g1 = group_indices[GROUP5[seq[idx]]]
        g2 = group_indices[GROUP5[seq[idx + 1]]]
        gdpc[g1, g2] += 1.0 / denom
    names = [f"ifeature_GAAC_{group}" for group in GROUP5_ORDER]
    names.extend([f"ifeature_GDPC_{g1}_{g2}" for g1 in GROUP5_ORDER for g2 in GROUP5_ORDER])
    return np.concatenate([gaac, gdpc.reshape(-1)]).tolist(), names


def ctd_group_sequence(seq: str, groups: tuple[str, str, str]) -> list[int]:
    group_lookup: dict[str, int] = {}
    for idx, residues in enumerate(groups, start=1):
        for aa in residues:
            group_lookup[aa] = idx
    return [group_lookup[aa] for aa in seq]


def ctd_features(seq: str) -> tuple[list[float], list[str]]:
    values: list[float] = []
    names: list[str] = []
    length = len(seq)
    for prop_name, groups in CTD_PROPERTIES.items():
        group_seq = ctd_group_sequence(seq, groups)
        for group_id in (1, 2, 3):
            values.append(group_seq.count(group_id) / length)
            names.append(f"ifeature_CTDC_{prop_name}_G{group_id}")
        transition_counts = {"12": 0, "13": 0, "23": 0}
        for left, right in zip(group_seq, group_seq[1:]):
            if left == right:
                continue
            key = "".join(str(item) for item in sorted((left, right)))
            transition_counts[key] += 1
        transition_denom = max(length - 1, 1)
        for key in ("12", "13", "23"):
            values.append(transition_counts[key] / transition_denom)
            names.append(f"ifeature_CTDT_{prop_name}_G{key}")
        for group_id in (1, 2, 3):
            positions = [idx + 1 for idx, value in enumerate(group_seq) if value == group_id]
            for percentile in (0, 25, 50, 75, 100):
                if not positions:
                    dist_value = 0.0
                else:
                    rank = int(math.ceil((percentile / 100.0) * len(positions))) - 1
                    rank = max(rank, 0)
                    dist_value = positions[rank] / length
                values.append(dist_value)
                names.append(f"ifeature_CTDD_{prop_name}_G{group_id}_{percentile}")
    return values, names


def ifeature_values(seq: str) -> tuple[list[float], list[str]]:
    parts = [aac_features(seq), dpc_features(seq), grouped_features(seq), ctd_features(seq)]
    values: list[float] = []
    names: list[str] = []
    for part_values, part_names in parts:
        values.extend(part_values)
        names.extend(part_names)
    return values, names


def matrix_from_rows(rows: list[dict[str, object]], extractor) -> tuple[np.ndarray, list[str]]:
    all_values = []
    names: list[str] | None = None
    for row in rows:
        values, feature_names = extractor(str(row["sequence_clean"]))
        if names is None:
            names = feature_names
        elif names != feature_names:
            raise RuntimeError("Feature names changed across rows.")
        all_values.append(values)
    return np.asarray(all_values, dtype=np.float32), names or []


def build_fusion_features(
    inner_train: list[dict[str, object]],
    validation: list[dict[str, object]],
    stage2_test: list[dict[str, object]],
    mode: str,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, list[str]]:
    if mode == "none":
        return None, None, None, []
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    names: list[str] = []
    if mode in {"manual", "manual_ifeature"}:
        x_train, manual_names = pp.build_feature_matrix(inner_train)
        x_val, val_names = pp.build_feature_matrix(validation)
        x_test, test_names = pp.build_feature_matrix(stage2_test)
        if manual_names != val_names or manual_names != test_names:
            raise RuntimeError("Manual feature manifests differ across splits.")
        train_parts.append(x_train.astype(np.float32))
        val_parts.append(x_val.astype(np.float32))
        test_parts.append(x_test.astype(np.float32))
        names.extend([f"manual_{name}" for name in manual_names])
    if mode in {"ifeature", "manual_ifeature"}:
        x_train, ifeature_names = matrix_from_rows(inner_train, ifeature_values)
        x_val, val_names = matrix_from_rows(validation, ifeature_values)
        x_test, test_names = matrix_from_rows(stage2_test, ifeature_values)
        if ifeature_names != val_names or ifeature_names != test_names:
            raise RuntimeError("iFeature-style feature manifests differ across splits.")
        train_parts.append(x_train)
        val_parts.append(x_val)
        test_parts.append(x_test)
        names.extend(ifeature_names)
    x_train = np.hstack(train_parts).astype(np.float32)
    x_val = np.hstack(val_parts).astype(np.float32)
    x_test = np.hstack(test_parts).astype(np.float32)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_val = scaler.transform(x_val).astype(np.float32)
    x_test = scaler.transform(x_test).astype(np.float32)
    return x_train, x_val, x_test, names


def split_train_validation(rows: list[dict[str, object]], val_fraction: float, seed: int) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    indices = np.arange(len(rows))
    signatures = np.asarray([multilabel_signature(row) for row in rows])
    _, counts = np.unique(signatures, return_counts=True)
    stratify = signatures if int(counts.min()) >= 2 else None
    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_fraction,
        random_state=seed,
        stratify=stratify,
    )
    return [rows[int(idx)] for idx in train_idx], [rows[int(idx)] for idx in val_idx]


class PeptideDataset(Dataset):
    def __init__(self, rows: list[dict[str, object]], features: np.ndarray | None = None) -> None:
        self.rows = rows
        self.features = features
        if self.features is not None and len(self.features) != len(self.rows):
            raise ValueError("Feature matrix row count does not match dataset rows.")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, object]:
        row = self.rows[idx]
        labels = np.asarray([int(row[label]) for label in MAIN_LABELS], dtype=np.float32)
        return {
            "sequence_clean": str(row["sequence_clean"]),
            "labels": labels,
            "features": None if self.features is None else self.features[idx],
        }


def make_collate_fn(tokenizer, max_length: int):
    def collate(batch: list[dict[str, object]]) -> dict[str, torch.Tensor | list[str]]:
        sequences = [str(item["sequence_clean"]) for item in batch]
        encoded = tokenizer(
            sequences,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
            return_special_tokens_mask=True,
        )
        labels = torch.tensor(np.asarray([item["labels"] for item in batch]), dtype=torch.float32)
        features = None
        if batch and batch[0]["features"] is not None:
            features = torch.tensor(np.asarray([item["features"] for item in batch]), dtype=torch.float32)
        return {
            "sequences": sequences,
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "special_tokens_mask": encoded["special_tokens_mask"],
            "labels": labels,
            "features": features,
        }

    return collate


class EsmPeptideClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels: int, dropout: float = 0.2, pooling: str = "mean", feature_dim: int = 0) -> None:
        super().__init__()
        if pooling not in {"mean", "cls"}:
            raise ValueError(f"Unsupported pooling: {pooling}")
        self.pooling = pooling
        self.feature_dim = feature_dim
        self.esm = EsmModel.from_pretrained(model_name)
        hidden_size = int(self.esm.config.hidden_size)
        if feature_dim:
            self.feature_encoder = nn.Sequential(
                nn.BatchNorm1d(feature_dim),
                nn.Linear(feature_dim, 128),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            hidden_size += 128
        else:
            self.feature_encoder = None
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_labels),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        special_tokens_mask: torch.Tensor,
        features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outputs = self.esm(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        if self.pooling == "cls":
            pooled = hidden[:, 0, :]
        else:
            residue_mask = (attention_mask == 1) & (special_tokens_mask == 0)
            weights = residue_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        if self.feature_encoder is not None:
            if features is None:
                raise ValueError("Model was initialized with feature_dim but no features were passed.")
            pooled = torch.cat([pooled, self.feature_encoder(features)], dim=1)
        return self.classifier(pooled)


def labels_matrix(rows: list[dict[str, object]]) -> np.ndarray:
    return np.asarray([[int(row[label]) for label in MAIN_LABELS] for row in rows], dtype=np.float32)


def class_pos_weight(rows: list[dict[str, object]]) -> torch.Tensor:
    labels = labels_matrix(rows)
    positives = np.maximum(labels.sum(axis=0), 1.0)
    negatives = np.maximum(labels.shape[0] - labels.sum(axis=0), 1.0)
    return torch.tensor(negatives / positives, dtype=torch.float32)


def predict(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()
    all_scores: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_sequences: list[str] = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            special_tokens_mask = batch["special_tokens_mask"].to(device)
            features = batch["features"]
            features = features.to(device) if features is not None else None
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(input_ids, attention_mask, special_tokens_mask, features)
            scores = torch.sigmoid(logits).detach().cpu().numpy()
            all_scores.append(scores)
            all_labels.append(batch["labels"].numpy())
            all_sequences.extend(batch["sequences"])
    return np.vstack(all_scores), np.vstack(all_labels), all_sequences


def best_thresholds(y_true: np.ndarray, scores: np.ndarray) -> np.ndarray:
    thresholds = []
    for idx in range(y_true.shape[1]):
        best_threshold = 0.5
        best_f1 = -1.0
        for threshold in np.linspace(0.05, 0.95, 91):
            f1 = f1_score(y_true[:, idx], scores[:, idx] >= threshold, zero_division=0)
            if f1 > best_f1:
                best_f1 = float(f1)
                best_threshold = float(threshold)
        thresholds.append(best_threshold)
    return np.asarray(thresholds, dtype=np.float32)


def safe_metric(func, *args, **kwargs) -> float:
    try:
        return float(func(*args, **kwargs))
    except ValueError:
        return float("nan")


def fmt(value: float | int | str) -> object:
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return round(value, 6)
    return value


def overall_metrics(y_true: np.ndarray, scores: np.ndarray, thresholds: np.ndarray, split: str) -> dict[str, object]:
    pred = (scores >= thresholds).astype(np.int32)
    return {
        "split": split,
        "model": "ESM2_8M_finetuned",
        "test_size": int(y_true.shape[0]),
        "labels": int(y_true.shape[1]),
        "subset_accuracy": fmt(float(accuracy_score(y_true, pred))),
        "hamming_accuracy": fmt(1.0 - float(hamming_loss(y_true, pred))),
        "micro_f1": fmt(float(f1_score(y_true, pred, average="micro", zero_division=0))),
        "macro_f1": fmt(float(f1_score(y_true, pred, average="macro", zero_division=0))),
        "micro_auroc": fmt(safe_metric(roc_auc_score, y_true, scores, average="micro")),
        "macro_auroc": fmt(safe_metric(roc_auc_score, y_true, scores, average="macro")),
        "micro_auprc": fmt(safe_metric(average_precision_score, y_true, scores, average="micro")),
        "macro_auprc": fmt(safe_metric(average_precision_score, y_true, scores, average="macro")),
    }


def label_metrics(y_true: np.ndarray, scores: np.ndarray, thresholds: np.ndarray) -> list[dict[str, object]]:
    pred = (scores >= thresholds).astype(np.int32)
    rows = []
    for idx, label in enumerate(MAIN_LABELS):
        rows.append(
            {
                "label": label,
                "test_positive": int(y_true[:, idx].sum()),
                "test_negative": int((y_true[:, idx] == 0).sum()),
                "threshold": fmt(float(thresholds[idx])),
                "accuracy": fmt(float(accuracy_score(y_true[:, idx], pred[:, idx]))),
                "precision": fmt(float(precision_score(y_true[:, idx], pred[:, idx], zero_division=0))),
                "recall": fmt(float(recall_score(y_true[:, idx], pred[:, idx], zero_division=0))),
                "f1": fmt(float(f1_score(y_true[:, idx], pred[:, idx], zero_division=0))),
                "auroc": fmt(safe_metric(roc_auc_score, y_true[:, idx], scores[:, idx])),
                "auprc": fmt(safe_metric(average_precision_score, y_true[:, idx], scores[:, idx])),
            }
        )
    return rows


def prediction_rows(sequences: list[str], y_true: np.ndarray, scores: np.ndarray, thresholds: np.ndarray) -> list[dict[str, object]]:
    pred = (scores >= thresholds).astype(np.int32)
    rows = []
    for i, seq in enumerate(sequences):
        row: dict[str, object] = {"sequence_clean": seq}
        for j, label in enumerate(MAIN_LABELS):
            row[f"true_{label}"] = int(y_true[i, j])
            row[f"score_{label}"] = fmt(float(scores[i, j]))
            row[f"pred_{label}"] = int(pred[i, j])
        rows.append(row)
    return rows


def read_baseline_rows() -> list[dict[str, str]]:
    return read_csv(BASELINE_CSV) if BASELINE_CSV.exists() else []


def write_report(
    args: argparse.Namespace,
    report_path: Path,
    validation: dict[str, object],
    train_history: list[dict[str, object]],
    summary: dict[str, object],
    labels: list[dict[str, object]],
    baseline_rows: list[dict[str, str]],
) -> None:
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    baseline_lines = "\n".join(
        f"| {row['model']} | {row['micro_auroc']} | {row['micro_auprc']} | {row['micro_f1']} | {row['subset_accuracy']} |"
        for row in baseline_rows
    )
    label_lines = "\n".join(
        f"| {row['label']} | {row['test_positive']} | {row['auroc']} | {row['auprc']} | {row['f1']} | {row['threshold']} |"
        for row in labels
    )
    last_history = train_history[-1] if train_history else {}
    report = f"""# ESM2-8M Fine-Tune Stage 2

Generated: {now}

## Setup

- Model: `{MODEL_NAME}`.
- Task: Stage 2 CVD peptide five-label classification.
- Train source: `{TRAIN_CSV}`.
- Test source: `{TEST_CSV}`.
- Train/validation split: fixed split inside the training CSV only.
- Test usage: final evaluation only.
- Device: `{validation['device']}`.
- Epochs requested: {args.epochs}; best epoch: {validation['best_epoch']}.
- Batch size: {args.batch_size}; learning rate: {args.lr}; max length: {args.max_length}.
- Pooling: `{validation['pooling']}`.
- Feature fusion: `{validation['feature_fusion']}` ({validation['feature_dim']} features).
- Loss weighting: `{validation['loss_weighting']}`.
- Thresholds: selected on validation predictions, then applied once to the test set.

## Validation

| Check | Value |
| --- | ---: |
| Stage 2 train rows | {validation['train_rows']} |
| Inner train rows | {validation['inner_train_rows']} |
| Validation rows | {validation['validation_rows']} |
| Test rows | {validation['test_rows']} |
| Train/test sequence overlap | {validation['train_test_overlap']} |
| Best validation micro AUPRC | {validation['best_val_micro_auprc']} |
| Feature dimension | {validation['feature_dim']} |
| Final logged train loss | {last_history.get('train_loss', '')} |
| Final logged validation micro AUPRC | {last_history.get('val_micro_auprc', '')} |

## Test Summary

| Model | Micro AUROC | Micro AUPRC | Micro F1 | Macro AUPRC | Macro F1 | Subset Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ESM2_8M_finetuned | {summary['micro_auroc']} | {summary['micro_auprc']} | {summary['micro_f1']} | {summary['macro_auprc']} | {summary['macro_f1']} | {summary['subset_accuracy']} |

## Existing Baselines

| Model | Micro AUROC | Micro AUPRC | Micro F1 | Subset Accuracy |
| --- | ---: | ---: | ---: | ---: |
{baseline_lines}

## Label Metrics

| Label | Test Positives | AUROC | AUPRC | F1 | Threshold |
| --- | ---: | ---: | ---: | ---: | ---: |
{label_lines}

## Notes

- This is a simple full fine-tune of ESM2-8M plus a single classification head.
- No source, evidence, or database ID fields are used as model inputs.
- The fixed held-out test CSV is not used for fitting weights, early stopping, or threshold selection.
"""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune ESM2-8M for Stage 2 CVD peptide multilabel classification.")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--val-fraction", type=float, default=0.18)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--loss-weighting", choices=["pos_weight", "none"], default="none")
    parser.add_argument("--pooling", choices=["mean", "cls"], default="cls")
    parser.add_argument("--feature-fusion", choices=["none", "manual", "ifeature", "manual_ifeature"], default="none")
    parser.add_argument("--run-tag", default="")
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = OUT_DIR / args.run_tag if args.run_tag else OUT_DIR
    report_path = REPORT_DIR / f"esm2_8m_finetune_stage2_{args.run_tag}.md" if args.run_tag else REPORT_DIR / "esm2_8m_finetune_stage2.md"
    out_dir.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    stage2_train = load_rows(TRAIN_CSV)
    stage2_test = load_rows(TEST_CSV)
    train_sequences = {str(row["sequence_clean"]) for row in stage2_train}
    test_sequences = {str(row["sequence_clean"]) for row in stage2_test}
    overlap = train_sequences & test_sequences
    if overlap:
        raise RuntimeError(f"Train/test sequence overlap detected: {len(overlap)}")

    inner_train, validation = split_train_validation(stage2_train, args.val_fraction, args.seed)
    train_features, val_features, test_features, feature_names = build_fusion_features(
        inner_train,
        validation,
        stage2_test,
        args.feature_fusion,
    )
    feature_dim = 0 if train_features is None else int(train_features.shape[1])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    collate_fn = make_collate_fn(tokenizer, args.max_length)
    train_loader = DataLoader(
        PeptideDataset(inner_train, train_features),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        PeptideDataset(validation, val_features),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        PeptideDataset(stage2_test, test_features),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(torch.cuda.is_available())
    model = EsmPeptideClassifier(MODEL_NAME, len(MAIN_LABELS), pooling=args.pooling, feature_dim=feature_dim).to(device)
    pos_weight = class_pos_weight(inner_train).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight) if args.loss_weighting == "pos_weight" else nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(len(train_loader) * args.epochs, 1)
    warmup_steps = max(int(total_steps * 0.08), 1)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_auprc = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    history: list[dict[str, object]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            special_tokens_mask = batch["special_tokens_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            features = batch["features"]
            features = features.to(device, non_blocking=True) if features is not None else None
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(input_ids, attention_mask, special_tokens_mask, features)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            batch_size = int(labels.shape[0])
            total_loss += float(loss.detach().cpu()) * batch_size
            total_examples += batch_size

        val_scores, val_true, _ = predict(model, val_loader, device, use_amp)
        val_micro_auprc = safe_metric(average_precision_score, val_true, val_scores, average="micro")
        val_micro_auroc = safe_metric(roc_auc_score, val_true, val_scores, average="micro")
        row = {
            "epoch": epoch,
            "train_loss": fmt(total_loss / max(total_examples, 1)),
            "val_micro_auprc": fmt(val_micro_auprc),
            "val_micro_auroc": fmt(val_micro_auroc),
            "learning_rate": fmt(float(scheduler.get_last_lr()[0])),
        }
        history.append(row)
        if val_micro_auprc > best_val_auprc:
            best_val_auprc = val_micro_auprc
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
        print(
            f"epoch={epoch} train_loss={row['train_loss']} val_micro_auprc={row['val_micro_auprc']} val_micro_auroc={row['val_micro_auroc']}",
            flush=True,
        )
        if stale_epochs >= args.patience:
            break

    if best_state is None:
        raise RuntimeError("No best model state captured.")
    model.load_state_dict(best_state)
    model.to(device)

    val_scores, val_true, _ = predict(model, val_loader, device, use_amp)
    thresholds = best_thresholds(val_true, val_scores)
    test_scores, test_true, test_sequences_ordered = predict(model, test_loader, device, use_amp)
    summary = overall_metrics(test_true, test_scores, thresholds, "test")
    label_rows = label_metrics(test_true, test_scores, thresholds)
    predictions = prediction_rows(test_sequences_ordered, test_true, test_scores, thresholds)

    validation_summary = {
        "model_name": MODEL_NAME,
        "device": str(device),
        "seed": args.seed,
        "train_rows": len(stage2_train),
        "inner_train_rows": len(inner_train),
        "validation_rows": len(validation),
        "test_rows": len(stage2_test),
        "train_test_overlap": len(overlap),
        "best_epoch": best_epoch,
        "best_val_micro_auprc": fmt(best_val_auprc),
        "loss_weighting": args.loss_weighting,
        "pooling": args.pooling,
        "feature_fusion": args.feature_fusion,
        "feature_dim": feature_dim,
        "pos_weight": [fmt(float(value)) for value in pos_weight.detach().cpu().numpy().tolist()] if args.loss_weighting == "pos_weight" else [],
        "thresholds": {label: fmt(float(thresholds[idx])) for idx, label in enumerate(MAIN_LABELS)},
        "args": vars(args),
    }

    write_csv(
        out_dir / "finetune_training_history.csv",
        history,
        ["epoch", "train_loss", "val_micro_auprc", "val_micro_auroc", "learning_rate"],
    )
    if feature_names:
        write_csv(
            out_dir / "finetune_feature_manifest.csv",
            [{"feature_index": idx, "feature_name": name} for idx, name in enumerate(feature_names)],
            ["feature_index", "feature_name"],
        )
    write_csv(
        out_dir / "finetune_summary_metrics.csv",
        [summary],
        [
            "split",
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
        out_dir / "finetune_label_metrics.csv",
        label_rows,
        ["label", "test_positive", "test_negative", "threshold", "accuracy", "precision", "recall", "f1", "auroc", "auprc"],
    )
    pred_fields = ["sequence_clean"]
    for label in MAIN_LABELS:
        pred_fields.extend([f"true_{label}", f"score_{label}", f"pred_{label}"])
    write_csv(out_dir / "finetune_test_predictions.csv", predictions, pred_fields)
    (out_dir / "finetune_validation.json").write_text(json.dumps(validation_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save(
        {
            "model_state_dict": best_state,
            "model_name": MODEL_NAME,
            "labels": MAIN_LABELS,
            "thresholds": thresholds.tolist(),
            "validation": validation_summary,
        },
        out_dir / "best_model.pt",
    )
    tokenizer.save_pretrained(out_dir / "tokenizer")
    write_report(args, report_path, validation_summary, history, summary, label_rows, read_baseline_rows())

    print(out_dir / "finetune_summary_metrics.csv")
    print(out_dir / "finetune_label_metrics.csv")
    print(out_dir / "best_model.pt")
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
