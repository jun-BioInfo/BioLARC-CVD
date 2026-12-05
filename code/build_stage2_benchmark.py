from __future__ import annotations

import csv
import datetime as dt
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

import run_two_stage_positive_preserving_model as pp
import run_two_stage_public_negative_model as base


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
SOURCE_STAGE2 = PROCESSED_DIR / "two_stage_positive_preserving" / "stage2_cvd_multilabel_dataset.csv"
OUT_DIR = PROCESSED_DIR / "stage2_benchmark"
REPORT_DIR = ROOT / "reports"

MAIN_LABELS = pp.MAIN_LABELS
DIRECT_LABELS = pp.DIRECT_LABELS
INDIRECT_LABELS = pp.INDIRECT_LABELS
AA20 = pp.AA20
SEED = 20260423
TEST_FRACTION = 0.20


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def multilabel_signature(row: dict[str, str]) -> str:
    labels = [label for label in MAIN_LABELS if int(row.get(label, "0") or 0)]
    return "|".join(labels) if labels else "none"


def load_rows() -> list[dict[str, object]]:
    if not SOURCE_STAGE2.exists():
        raise FileNotFoundError(f"Missing Stage 2 dataset: {SOURCE_STAGE2}")
    seen = set()
    rows: list[dict[str, object]] = []
    for row in read_csv(SOURCE_STAGE2):
        seq = str(row["sequence_clean"]).strip().upper()
        if seq in seen:
            raise ValueError(f"Duplicate sequence in source Stage 2 dataset: {seq}")
        seen.add(seq)
        if not seq or set(seq) - AA20:
            raise ValueError(f"Noncanonical sequence in source Stage 2 dataset: {seq}")
        label_count = sum(int(row.get(label, "0") or 0) for label in MAIN_LABELS)
        if label_count == 0:
            raise ValueError(f"Stage 2 source row lacks main labels: {seq}")
        out: dict[str, object] = dict(row)
        out["sequence_clean"] = seq
        out["length_calc"] = int(row["length_calc"])
        out["starts_with_M"] = int(row.get("starts_with_M", "0") or 0)
        out["main_label_count"] = label_count
        out["multilabel_signature"] = multilabel_signature(row)
        for label in MAIN_LABELS:
            out[label] = int(row.get(label, "0") or 0)
        rows.append(out)
    return sorted(rows, key=lambda row: str(row["sequence_clean"]))


def split_rows(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rng = random.Random(SEED)
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["multilabel_signature"])].append(row)

    train_rows: list[dict[str, object]] = []
    test_rows: list[dict[str, object]] = []
    rare_rows: list[dict[str, object]] = []
    for signature, group in grouped.items():
        group_sorted = sorted(group, key=lambda row: str(row["sequence_clean"]))
        rng.shuffle(group_sorted)
        if len(group_sorted) >= 5:
            test_n = max(1, round(len(group_sorted) * TEST_FRACTION))
            test_rows.extend(group_sorted[:test_n])
            train_rows.extend(group_sorted[test_n:])
        else:
            rare_rows.extend(group_sorted)

    # Rare exact label-combinations are assigned with a deterministic global pass
    # while preserving at least one positive per label in both train and test.
    rng.shuffle(rare_rows)
    target_test = round(len(rows) * TEST_FRACTION)
    for row in rare_rows:
        if len(test_rows) < target_test:
            test_rows.append(row)
        else:
            train_rows.append(row)

    def label_counts(items: list[dict[str, object]]) -> Counter:
        counts = Counter()
        for item in items:
            for label in MAIN_LABELS:
                counts[label] += int(item.get(label, 0) or 0)
        return counts

    # If a rare label ended up missing in either split, move the lowest-impact row.
    for label in MAIN_LABELS:
        train_counts = label_counts(train_rows)
        test_counts = label_counts(test_rows)
        if train_counts[label] == 0:
            candidates = [row for row in test_rows if int(row.get(label, 0) or 0)]
            if candidates:
                moved = min(candidates, key=lambda row: int(row["main_label_count"]))
                test_rows.remove(moved)
                train_rows.append(moved)
        test_counts = label_counts(test_rows)
        if test_counts[label] == 0:
            candidates = [row for row in train_rows if int(row.get(label, 0) or 0)]
            if candidates:
                moved = min(candidates, key=lambda row: int(row["main_label_count"]))
                train_rows.remove(moved)
                test_rows.append(moved)

    for row in train_rows:
        row["benchmark_split"] = "train"
    for row in test_rows:
        row["benchmark_split"] = "test"
    return (
        sorted(train_rows, key=lambda row: str(row["sequence_clean"])),
        sorted(test_rows, key=lambda row: str(row["sequence_clean"])),
    )


def row_fields() -> list[str]:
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


def split_manifest(train_rows: list[dict[str, object]], test_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    rows = []
    for split_name, items in [("train", train_rows), ("test", test_rows)]:
        for row in items:
            rows.append(
                {
                    "sequence_clean": row["sequence_clean"],
                    "benchmark_split": split_name,
                    "length_calc": row["length_calc"],
                    "length_group": row["length_group"],
                    "main_label_count": row["main_label_count"],
                    "multilabel_signature": row["multilabel_signature"],
                    **{label: row[label] for label in MAIN_LABELS},
                }
            )
    return sorted(rows, key=lambda row: str(row["sequence_clean"]))


def label_distribution(train_rows: list[dict[str, object]], test_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    rows = []
    total_n = len(train_rows) + len(test_rows)
    for label in MAIN_LABELS:
        train_pos = sum(int(row[label]) for row in train_rows)
        test_pos = sum(int(row[label]) for row in test_rows)
        total_pos = train_pos + test_pos
        rows.append(
            {
                "label": label,
                "train_positive": train_pos,
                "test_positive": test_pos,
                "total_positive": total_pos,
                "train_prevalence": round(train_pos / len(train_rows), 6),
                "test_prevalence": round(test_pos / len(test_rows), 6),
                "overall_prevalence": round(total_pos / total_n, 6),
            }
        )
    return rows


def signature_distribution(train_rows: list[dict[str, object]], test_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    train_counts = Counter(str(row["multilabel_signature"]) for row in train_rows)
    test_counts = Counter(str(row["multilabel_signature"]) for row in test_rows)
    signatures = sorted(set(train_counts) | set(test_counts))
    return [
        {
            "multilabel_signature": signature,
            "train_count": train_counts.get(signature, 0),
            "test_count": test_counts.get(signature, 0),
            "total_count": train_counts.get(signature, 0) + test_counts.get(signature, 0),
        }
        for signature in signatures
    ]


def length_distribution(train_rows: list[dict[str, object]], test_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    train_counts = Counter(int(row["length_calc"]) for row in train_rows)
    test_counts = Counter(int(row["length_calc"]) for row in test_rows)
    return [
        {
            "length_calc": length,
            "train_count": train_counts.get(length, 0),
            "test_count": test_counts.get(length, 0),
            "total_count": train_counts.get(length, 0) + test_counts.get(length, 0),
        }
        for length in sorted(set(train_counts) | set(test_counts))
    ]


def build_features(train_rows: list[dict[str, object]], test_rows: list[dict[str, object]]) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, object]]:
    X_train_raw, feature_names = pp.build_feature_matrix(train_rows)
    X_test_raw, feature_names_test = pp.build_feature_matrix(test_rows)
    if feature_names != feature_names_test:
        raise RuntimeError("Train and test feature names differ.")
    X_train, X_test = base.standardize(X_train_raw, X_test_raw)
    scaler = {
        "feature_names": feature_names,
        "mean": [float(x) for x in X_train_raw.mean(axis=0)],
        "std": [float(x) if float(x) != 0.0 else 1.0 for x in X_train_raw.std(axis=0)],
        "fit_on": "train_only",
        "test_transform": "using_train_mean_std_only",
    }
    return X_train, X_test, feature_names, scaler


def run_benchmark_model(train_rows: list[dict[str, object]], test_rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]], list[str], dict[str, object]]:
    X_train, X_test, feature_names, scaler = build_features(train_rows, test_rows)
    y_true: dict[str, np.ndarray] = {}
    y_scores: dict[str, np.ndarray] = {}
    y_pred: dict[str, np.ndarray] = {}
    thresholds = {}
    for li, label in enumerate(MAIN_LABELS):
        y_train = np.asarray([int(row[label]) for row in train_rows], dtype=float)
        y_test = np.asarray([int(row[label]) for row in test_rows], dtype=float)
        weights, bias = base.fit_logistic_binary(X_train, y_train, seed=SEED + li)
        train_scores = base.sigmoid(X_train @ weights + bias)
        test_scores = base.sigmoid(X_test @ weights + bias)
        threshold = base.best_threshold(y_train, train_scores)
        thresholds[label] = round(threshold, 4)
        y_true[label] = y_test
        y_scores[label] = test_scores
        y_pred[label] = test_scores >= threshold

    metrics = []
    summaries = []
    for group_name, labels in {
        "overall": MAIN_LABELS,
        "direct_cvd_labels": [label for label in MAIN_LABELS if label in DIRECT_LABELS],
        "indirect_cardiometabolic_labels": [label for label in MAIN_LABELS if label in INDIRECT_LABELS],
    }.items():
        label_rows, summary = pp.evaluate_multilabel_group(y_true, y_scores, y_pred, labels, group_name)
        metrics.extend(label_rows)
        summaries.append(summary)

    model_info = {
        "model": "one-vs-rest logistic regression baseline",
        "seed": SEED,
        "feature_count": len(feature_names),
        "thresholds_fit_on": "train_only",
        "thresholds": thresholds,
        "scaler": scaler,
    }
    return metrics, summaries, feature_names, model_info


def validation_report(train_rows: list[dict[str, object]], test_rows: list[dict[str, object]]) -> dict[str, object]:
    train_sequences = {str(row["sequence_clean"]) for row in train_rows}
    test_sequences = {str(row["sequence_clean"]) for row in test_rows}
    return {
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "total_rows": len(train_rows) + len(test_rows),
        "train_duplicate_sequences": len(train_rows) - len(train_sequences),
        "test_duplicate_sequences": len(test_rows) - len(test_sequences),
        "train_test_sequence_overlap": len(train_sequences & test_sequences),
        "train_noncanonical_rows": sum(1 for row in train_rows if set(str(row["sequence_clean"])) - AA20),
        "test_noncanonical_rows": sum(1 for row in test_rows if set(str(row["sequence_clean"])) - AA20),
        "train_zero_label_rows": sum(1 for row in train_rows if sum(int(row[label]) for label in MAIN_LABELS) == 0),
        "test_zero_label_rows": sum(1 for row in test_rows if sum(int(row[label]) for label in MAIN_LABELS) == 0),
    }


def write_report(
    train_rows: list[dict[str, object]],
    test_rows: list[dict[str, object]],
    validation: dict[str, object],
    label_dist: list[dict[str, object]],
    signature_dist: list[dict[str, object]],
    metrics: list[dict[str, object]],
    summaries: list[dict[str, object]],
    model_info: dict[str, object],
) -> None:
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    label_lines = "\n".join(
        f"| {row['label']} | {row['train_positive']} | {row['test_positive']} | {row['total_positive']} | {row['train_prevalence']} | {row['test_prevalence']} |"
        for row in label_dist
    )
    signature_lines = "\n".join(
        f"| {row['multilabel_signature']} | {row['train_count']} | {row['test_count']} | {row['total_count']} |"
        for row in sorted(signature_dist, key=lambda item: item["total_count"], reverse=True)
    )
    summary_lines = "\n".join(
        f"| {row['eval_group']} | {row['test_size']} | {row['evaluated_labels']} | {row['micro_auroc']} | {row['micro_auprc']} | {row['micro_f1']} | {row['macro_auprc']} | {row['macro_f1']} |"
        for row in summaries
    )
    metric_lines = "\n".join(
        f"| {row['eval_group']} | {row['label']} | {row['test_positive']} | {row['auroc']} | {row['auprc']} | {row['f1']} | {row['precision']} | {row['recall']} |"
        for row in metrics
    )
    report = f"""# Stage 2 CVD Multilabel Benchmark

Generated: {now}

## Benchmark Files

- Train: `data/processed/stage2_benchmark/stage2_train.csv`
- Test: `data/processed/stage2_benchmark/stage2_test.csv`
- Split manifest: `data/processed/stage2_benchmark/stage2_split_manifest.csv`
- Baseline metrics: `data/processed/stage2_benchmark/stage2_benchmark_label_metrics.csv`

## Split Rules

- Dataset: Stage 2 CVD-positive peptides only.
- Task: five-label multilabel classification over {', '.join(MAIN_LABELS)}.
- Seed: {SEED}.
- Test fraction: {TEST_FRACTION}.
- Split unit: exact `sequence_clean`.
- Test sequences are never used to fit model parameters, feature scaling, or thresholds.
- The baseline uses fixed sequence-derived features only; train-set mean/std are applied to test.
- No source/evidence/source ID/URL fields are used as model features.
- No short-only benchmark is reported.

## Validation

- Train rows: {validation['train_rows']}.
- Test rows: {validation['test_rows']}.
- Train duplicate sequences: {validation['train_duplicate_sequences']}.
- Test duplicate sequences: {validation['test_duplicate_sequences']}.
- Train-test exact sequence overlap: {validation['train_test_sequence_overlap']}.
- Train noncanonical rows: {validation['train_noncanonical_rows']}.
- Test noncanonical rows: {validation['test_noncanonical_rows']}.
- Train zero-label rows: {validation['train_zero_label_rows']}.
- Test zero-label rows: {validation['test_zero_label_rows']}.

## Label Distribution

| Label | Train Positives | Test Positives | Total Positives | Train Prevalence | Test Prevalence |
| --- | ---: | ---: | ---: | ---: | ---: |
{label_lines}

## Multilabel Signature Distribution

| Label Signature | Train Count | Test Count | Total Count |
| --- | ---: | ---: | ---: |
{signature_lines}

## Baseline Model

- Model: {model_info['model']}.
- Feature count: {model_info['feature_count']}.
- Scaling and thresholds are fitted on train only.

| Group | Test Size | Labels | Micro AUROC | Micro AUPRC | Micro F1 | Macro AUPRC | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{summary_lines}

## Label Metrics

| Group | Label | Test Positives | AUROC | AUPRC | F1 | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{metric_lines}

## Usage

Use `stage2_train.csv` for all training, model selection, feature scaling, threshold fitting, and hyperparameter choices. Keep `stage2_test.csv` sealed until the final benchmark evaluation.
"""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "stage2_benchmark.md").write_text(report, encoding="utf-8")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    train_rows, test_rows = split_rows(rows)
    validation = validation_report(train_rows, test_rows)
    if any(
        validation[key]
        for key in [
            "train_duplicate_sequences",
            "test_duplicate_sequences",
            "train_test_sequence_overlap",
            "train_noncanonical_rows",
            "test_noncanonical_rows",
            "train_zero_label_rows",
            "test_zero_label_rows",
        ]
    ):
        raise RuntimeError(f"Benchmark validation failed: {validation}")

    fields = row_fields()
    write_csv(OUT_DIR / "stage2_train.csv", train_rows, fields)
    write_csv(OUT_DIR / "stage2_test.csv", test_rows, fields)
    write_csv(
        OUT_DIR / "stage2_split_manifest.csv",
        split_manifest(train_rows, test_rows),
        ["sequence_clean", "benchmark_split", "length_calc", "length_group", "main_label_count", "multilabel_signature"] + MAIN_LABELS,
    )
    label_dist = label_distribution(train_rows, test_rows)
    signature_dist = signature_distribution(train_rows, test_rows)
    length_dist = length_distribution(train_rows, test_rows)
    write_csv(
        OUT_DIR / "stage2_label_distribution.csv",
        label_dist,
        ["label", "train_positive", "test_positive", "total_positive", "train_prevalence", "test_prevalence", "overall_prevalence"],
    )
    write_csv(
        OUT_DIR / "stage2_multilabel_signature_distribution.csv",
        signature_dist,
        ["multilabel_signature", "train_count", "test_count", "total_count"],
    )
    write_csv(
        OUT_DIR / "stage2_length_distribution.csv",
        length_dist,
        ["length_calc", "train_count", "test_count", "total_count"],
    )
    metrics, summaries, feature_names, model_info = run_benchmark_model(train_rows, test_rows)
    write_csv(
        OUT_DIR / "stage2_benchmark_label_metrics.csv",
        metrics,
        ["eval_group", "label", "test_size", "test_positive", "precision", "recall", "f1", "auprc", "auroc"],
    )
    write_csv(
        OUT_DIR / "stage2_benchmark_summary_metrics.csv",
        summaries,
        ["eval_group", "test_size", "evaluated_labels", "micro_f1", "micro_auprc", "micro_auroc", "macro_f1", "macro_auprc", "macro_auroc"],
    )
    write_csv(
        OUT_DIR / "stage2_feature_manifest.csv",
        pp.feature_manifest(feature_names, "stage2_benchmark"),
        ["stage", "feature_index", "feature_name", "feature_group"],
    )
    (OUT_DIR / "stage2_benchmark_model_info.json").write_text(json.dumps(model_info, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(train_rows, test_rows, validation, label_dist, signature_dist, metrics, summaries, model_info)

    print(f"train_rows={len(train_rows)} test_rows={len(test_rows)} overlap={validation['train_test_sequence_overlap']}")
    print(OUT_DIR / "stage2_train.csv")
    print(OUT_DIR / "stage2_test.csv")
    print(OUT_DIR / "stage2_benchmark_summary_metrics.csv")
    print(REPORT_DIR / "stage2_benchmark.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
