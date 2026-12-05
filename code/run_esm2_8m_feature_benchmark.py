from __future__ import annotations

import csv
import datetime as dt
import json
import math
import os
import random
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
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
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from transformers import AutoTokenizer, EsmModel
from xgboost import XGBClassifier

import run_two_stage_positive_preserving_model as pp


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
OUT_DIR = PROCESSED_DIR / "esm2_8m"
REPORT_DIR = ROOT / "reports"

TRAIN_CSV = PROCESSED_DIR / "two_stage_benchmark" / "stage2_train.csv"
TEST_CSV = PROCESSED_DIR / "two_stage_benchmark" / "stage2_test.csv"

MODEL_NAME = "facebook/esm2_t6_8M_UR50D"
MODEL_SHORT = "esm2_t6_8M_UR50D"
SEED = 20260423
MAIN_LABELS = [
    "ACE_inhibitory",
    "antihypertensive",
    "antioxidant",
    "DPP_IV_inhibitory",
    "antithrombotic_anticoagulant",
]
AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")
AA20 = set(AA_ORDER)
HYDROPHOBIC = set("AILMFWVYPC")
AROMATIC = set("FYW")
ACIDIC = set("DE")
BASIC = set("KRH")
KD = {
    "A": 1.8,
    "C": 2.5,
    "D": -3.5,
    "E": -3.5,
    "F": 2.8,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "K": -3.9,
    "L": 3.8,
    "M": 1.9,
    "N": -3.5,
    "P": -1.6,
    "Q": -3.5,
    "R": -4.5,
    "S": -0.8,
    "T": -0.7,
    "V": 4.2,
    "W": -0.9,
    "Y": -1.3,
}
RESIDUE_FORMULA = {
    "A": {"C": 3, "H": 5, "N": 1, "O": 1, "S": 0},
    "C": {"C": 3, "H": 5, "N": 1, "O": 1, "S": 1},
    "D": {"C": 4, "H": 5, "N": 1, "O": 3, "S": 0},
    "E": {"C": 5, "H": 7, "N": 1, "O": 3, "S": 0},
    "F": {"C": 9, "H": 9, "N": 1, "O": 1, "S": 0},
    "G": {"C": 2, "H": 3, "N": 1, "O": 1, "S": 0},
    "H": {"C": 6, "H": 7, "N": 3, "O": 1, "S": 0},
    "I": {"C": 6, "H": 11, "N": 1, "O": 1, "S": 0},
    "K": {"C": 6, "H": 12, "N": 2, "O": 1, "S": 0},
    "L": {"C": 6, "H": 11, "N": 1, "O": 1, "S": 0},
    "M": {"C": 5, "H": 9, "N": 1, "O": 1, "S": 1},
    "N": {"C": 4, "H": 6, "N": 2, "O": 2, "S": 0},
    "P": {"C": 5, "H": 7, "N": 1, "O": 1, "S": 0},
    "Q": {"C": 5, "H": 8, "N": 2, "O": 2, "S": 0},
    "R": {"C": 6, "H": 12, "N": 4, "O": 1, "S": 0},
    "S": {"C": 3, "H": 5, "N": 1, "O": 2, "S": 0},
    "T": {"C": 4, "H": 7, "N": 1, "O": 2, "S": 0},
    "V": {"C": 5, "H": 9, "N": 1, "O": 1, "S": 0},
    "W": {"C": 11, "H": 10, "N": 2, "O": 1, "S": 0},
    "Y": {"C": 9, "H": 9, "N": 1, "O": 2, "S": 0},
}
ELEMENT_MASS = {"C": 12.0, "H": 1.00782503223, "N": 14.00307400443, "O": 15.99491461957, "S": 31.9720711744}
ISOTOPE_PROBS = {
    "C": [0.9893, 0.0107],
    "H": [0.999885, 0.000115],
    "N": [0.99636, 0.00364],
    "O": [0.99757, 0.00038, 0.00205],
    "S": [0.9499, 0.0075, 0.0425, 0.0, 0.0001],
}
FEATURE_SETS = [
    "Manual_only",
    "Manual_ESM",
    "ESM_only",
    "ESM_physchem",
    "ESM_short_style",
    "ESM_short_style_formula_physchem",
]
SCOPES = ["all", "short_2_5", "long_6_50"]
ENABLED_MODELS = [item.strip() for item in os.environ.get("ESM2_BENCHMARK_MODELS", "LR,XGBoost").split(",") if item.strip()]
ENABLED_FEATURE_SETS = [
    item.strip()
    for item in os.environ.get("ESM2_BENCHMARK_FEATURE_SETS", ",".join(FEATURE_SETS)).split(",")
    if item.strip()
]
ENABLED_SCOPES = [
    item.strip()
    for item in os.environ.get("ESM2_BENCHMARK_SCOPES", ",".join(SCOPES)).split(",")
    if item.strip()
]
RUN_TAG = os.environ.get("ESM2_BENCHMARK_RUN_TAG", "").strip()


def tagged_name(stem: str, suffix: str) -> str:
    if RUN_TAG:
        return f"{stem}_{RUN_TAG}{suffix}"
    return f"{stem}{suffix}"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_rows() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rows_by_split = []
    for split, path in [("train", TRAIN_CSV), ("test", TEST_CSV)]:
        rows = []
        for row in read_csv(path):
            seq = row["sequence_clean"].strip().upper()
            if not seq or set(seq) - AA20:
                raise ValueError(f"Noncanonical sequence in {path}: {seq}")
            out: dict[str, object] = dict(row)
            out["sequence_clean"] = seq
            out["benchmark_split"] = split
            out["length_calc"] = int(row["length_calc"])
            for label in MAIN_LABELS:
                out[label] = int(row[label])
            rows.append(out)
        rows_by_split.append(sorted(rows, key=lambda item: item["sequence_clean"]))
    return rows_by_split[0], rows_by_split[1]


def embedding_paths() -> tuple[Path, Path, Path]:
    return (
        OUT_DIR / f"{MODEL_SHORT}_stage2_embeddings.npz",
        OUT_DIR / f"{MODEL_SHORT}_stage2_embedding_manifest.csv",
        OUT_DIR / f"{MODEL_SHORT}_stage2_embedding_metadata.json",
    )


def validate_existing_cache(
    train_rows: list[dict[str, object]],
    test_rows: list[dict[str, object]],
) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    npz_path, manifest_path, metadata_path = embedding_paths()
    if not npz_path.exists() or not manifest_path.exists() or not metadata_path.exists():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = [row["sequence_clean"] for row in train_rows + test_rows]
    if metadata.get("model_name") != MODEL_NAME or metadata.get("embedding_dim") != 320 or metadata.get("sequence_count") != len(expected):
        return None
    data = np.load(npz_path, allow_pickle=True)
    sequences = [str(x) for x in data["sequence_clean"].tolist()]
    if sequences != expected:
        return None
    mean_embeddings = np.asarray(data["mean_embeddings"], dtype=np.float32)
    cls_embeddings = np.asarray(data["cls_embeddings"], dtype=np.float32)
    if mean_embeddings.shape != (len(expected), 320) or cls_embeddings.shape != (len(expected), 320):
        return None
    if np.isnan(mean_embeddings).any() or np.isnan(cls_embeddings).any():
        return None
    return mean_embeddings, cls_embeddings, sequences


def compute_esm_embeddings(
    train_rows: list[dict[str, object]],
    test_rows: list[dict[str, object]],
    initial_batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    cached = validate_existing_cache(train_rows, test_rows)
    if cached is not None:
        return cached

    rows = train_rows + test_rows
    sequences = [str(row["sequence_clean"]) for row in rows]
    splits = [str(row["benchmark_split"]) for row in rows]
    lengths = [int(row["length_calc"]) for row in rows]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = EsmModel.from_pretrained(MODEL_NAME)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    mean_batches = []
    cls_batches = []
    batch_size = initial_batch_size
    idx = 0
    while idx < len(sequences):
        batch_sequences = sequences[idx : idx + batch_size]
        try:
            encoded = tokenizer(
                batch_sequences,
                return_tensors="pt",
                padding=True,
                return_special_tokens_mask=True,
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            with torch.no_grad():
                outputs = model(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"])
            hidden = outputs.last_hidden_state
            token_mask = encoded["attention_mask"].bool() & (~encoded["special_tokens_mask"].bool())
            denom = token_mask.sum(dim=1).clamp(min=1).unsqueeze(-1)
            mean = (hidden * token_mask.unsqueeze(-1)).sum(dim=1) / denom
            cls = hidden[:, 0, :]
            mean_batches.append(mean.detach().cpu().numpy().astype(np.float32))
            cls_batches.append(cls.detach().cpu().numpy().astype(np.float32))
            idx += batch_size
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and batch_size > 1:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                batch_size = max(1, batch_size // 2)
                continue
            raise

    mean_embeddings = np.vstack(mean_batches).astype(np.float32)
    cls_embeddings = np.vstack(cls_batches).astype(np.float32)
    if mean_embeddings.shape[1] != 320 or cls_embeddings.shape[1] != 320:
        raise RuntimeError(f"Unexpected ESM embedding shape: mean={mean_embeddings.shape}, cls={cls_embeddings.shape}")
    if np.isnan(mean_embeddings).any() or np.isnan(cls_embeddings).any():
        raise RuntimeError("ESM embeddings contain NaN.")

    npz_path, manifest_path, metadata_path = embedding_paths()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        sequence_clean=np.asarray(sequences, dtype=object),
        benchmark_split=np.asarray(splits, dtype=object),
        length_calc=np.asarray(lengths, dtype=np.int16),
        mean_embeddings=mean_embeddings,
        cls_embeddings=cls_embeddings,
    )
    write_csv(
        manifest_path,
        [
            {
                "embedding_index": i,
                "sequence_clean": seq,
                "benchmark_split": splits[i],
                "length_calc": lengths[i],
                "model_name": MODEL_NAME,
                "pooling": "mean_real_aa_tokens_and_cls_token0",
                "embedding_dim": 320,
            }
            for i, seq in enumerate(sequences)
        ],
        ["embedding_index", "sequence_clean", "benchmark_split", "length_calc", "model_name", "pooling", "embedding_dim"],
    )
    metadata = {
        "model_name": MODEL_NAME,
        "embedding_dim": 320,
        "sequence_count": len(sequences),
        "train_count": len(train_rows),
        "test_count": len(test_rows),
        "pooling": {
            "mean_embeddings": "mean over real amino-acid tokens only; excludes special tokens and padding",
            "cls_embeddings": "token 0 hidden state",
        },
        "device": str(device),
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return mean_embeddings, cls_embeddings, sequences


def sequence_descriptors(seq: str) -> list[float]:
    length = len(seq)
    counts = Counter(seq)
    hydrophobic = sum(counts[aa] for aa in HYDROPHOBIC)
    aromatic = sum(counts[aa] for aa in AROMATIC)
    acidic = sum(counts[aa] for aa in ACIDIC)
    basic = sum(counts[aa] for aa in BASIC)
    return [
        float(length),
        math.log1p(length),
        1.0 if length <= 5 else 0.0,
        sum(KD[aa] for aa in seq) / length,
        counts["K"] + counts["R"] + 0.1 * counts["H"] - counts["D"] - counts["E"],
        hydrophobic / length,
        aromatic / length,
        (acidic + basic) / length,
        counts["P"] / length,
        counts["G"] / length,
        len(set(seq)) / length,
    ]


def sequence_descriptor_names() -> list[str]:
    return [
        "length",
        "log_length",
        "is_short_2_5",
        "mean_kd_hydropathy",
        "net_charge_approx_ph7",
        "hydrophobic_fraction",
        "aromatic_fraction",
        "charged_fraction",
        "proline_fraction",
        "glycine_fraction",
        "unique_residue_fraction",
    ]


def formula_counts(seq: str) -> dict[str, int]:
    counts = {element: 0 for element in ["C", "H", "N", "O", "S"]}
    for aa in seq:
        for element, value in RESIDUE_FORMULA[aa].items():
            counts[element] += value
    counts["H"] += 2
    counts["O"] += 1
    return counts


def isotope_distribution(counts: dict[str, int], max_shift: int = 8) -> list[float]:
    distribution = np.zeros(max_shift + 1, dtype=np.float64)
    distribution[0] = 1.0
    for element, atom_count in counts.items():
        atom_poly = np.zeros(max_shift + 1, dtype=np.float64)
        probs = ISOTOPE_PROBS[element]
        atom_poly[: min(len(probs), max_shift + 1)] = probs[: max_shift + 1]
        element_dist = np.zeros(max_shift + 1, dtype=np.float64)
        element_dist[0] = 1.0
        for _ in range(atom_count):
            element_dist = np.convolve(element_dist, atom_poly)[: max_shift + 1]
        distribution = np.convolve(distribution, element_dist)[: max_shift + 1]
    total = distribution.sum()
    if total > 0:
        distribution /= total
    return distribution.tolist()


class FormulaTransformer:
    def __init__(self, train_sequences: list[str], bins: int = 16) -> None:
        self.elements = ["C", "H", "N", "O", "S"]
        self.bins = bins
        train_counts = [formula_counts(seq) for seq in train_sequences]
        self.centers: dict[str, np.ndarray] = {}
        self.widths: dict[str, float] = {}
        for element in self.elements:
            values = np.asarray([counts[element] for counts in train_counts], dtype=float)
            min_value = float(values.min())
            max_value = float(values.max())
            if min_value == max_value:
                max_value = min_value + 1.0
            centers = np.linspace(min_value, max_value, bins)
            spacing = centers[1] - centers[0] if bins > 1 else 1.0
            self.centers[element] = centers
            self.widths[element] = float(spacing if spacing > 0 else 1.0)

    def names(self) -> list[str]:
        names = []
        for element in self.elements:
            names.append(f"formula_count_{element}")
        for element in self.elements:
            names.append(f"formula_count_per_len_{element}")
        names.extend(["formula_ratio_C_N", "formula_ratio_O_N", "formula_ratio_H_C", "formula_s_indicator"])
        names.extend(["formula_exact_mass", "formula_mass_defect", "formula_dbe_like"])
        for element in self.elements:
            names.extend([f"formula_rbf_{element}_{idx:02d}" for idx in range(self.bins)])
        names.extend([f"isotope_M_plus_{idx}" for idx in range(9)])
        return names

    def transform_one(self, seq: str) -> list[float]:
        counts = formula_counts(seq)
        length = len(seq)
        values: list[float] = []
        values.extend([float(counts[element]) for element in self.elements])
        values.extend([counts[element] / length for element in self.elements])
        n = max(counts["N"], 1)
        c = max(counts["C"], 1)
        values.extend([counts["C"] / n, counts["O"] / n, counts["H"] / c, 1.0 if counts["S"] > 0 else 0.0])
        mass = sum(counts[element] * ELEMENT_MASS[element] for element in self.elements)
        dbe_like = counts["C"] - counts["H"] / 2.0 + counts["N"] / 2.0 + 1.0
        values.extend([mass, mass - math.floor(mass), dbe_like])
        for element in self.elements:
            x = float(counts[element])
            centers = self.centers[element]
            width = self.widths[element]
            values.extend(np.exp(-0.5 * ((x - centers) / width) ** 2).tolist())
        values.extend(isotope_distribution(counts, max_shift=8))
        return values

    def transform(self, rows: list[dict[str, object]]) -> np.ndarray:
        return np.asarray([self.transform_one(str(row["sequence_clean"])) for row in rows], dtype=np.float32)


class ShortStyleTransformer:
    def __init__(self, train_sequences: list[str], top_kmers: int = 1024, top_terminals: int = 512) -> None:
        kmer_counts = Counter()
        terminal_counts = Counter()
        for seq in train_sequences:
            for k in (1, 2, 3):
                for idx in range(0, len(seq) - k + 1):
                    kmer_counts[f"k{k}_{seq[idx:idx+k]}"] += 1
            for k in (2, 3):
                if len(seq) >= k:
                    terminal_counts[f"n{k}_{seq[:k]}"] += 1
                    terminal_counts[f"c{k}_{seq[-k:]}"] += 1
        self.kmer_vocab = [name for name, _ in kmer_counts.most_common(top_kmers)]
        self.terminal_vocab = [name for name, _ in terminal_counts.most_common(top_terminals)]
        self.kmer_index = {name: idx for idx, name in enumerate(self.kmer_vocab)}
        self.terminal_index = {name: idx for idx, name in enumerate(self.terminal_vocab)}

    def names(self) -> list[str]:
        names = []
        names.extend([f"aa_fraction_{aa}" for aa in AA_ORDER])
        for side in ["first", "last"]:
            for pos in range(1, 6):
                for token in AA_ORDER + ["PAD"]:
                    names.append(f"{side}{pos}_{token}")
        names.extend([f"kmer_presence_{name}" for name in self.kmer_vocab])
        names.extend([f"terminal_presence_{name}" for name in self.terminal_vocab])
        return names

    def transform_one(self, seq: str) -> list[float]:
        length = len(seq)
        counts = Counter(seq)
        values: list[float] = [counts[aa] / length for aa in AA_ORDER]
        for side in ["first", "last"]:
            source = seq if side == "first" else seq[::-1]
            for pos in range(1, 6):
                token = source[pos - 1] if pos <= len(source) else "PAD"
                values.extend([1.0 if token == aa else 0.0 for aa in AA_ORDER + ["PAD"]])
        kmer_values = np.zeros(len(self.kmer_vocab), dtype=np.float32)
        terminal_values = np.zeros(len(self.terminal_vocab), dtype=np.float32)
        for k in (1, 2, 3):
            denom = max(len(seq) - k + 1, 1)
            for idx in range(0, len(seq) - k + 1):
                key = f"k{k}_{seq[idx:idx+k]}"
                vocab_idx = self.kmer_index.get(key)
                if vocab_idx is not None:
                    kmer_values[vocab_idx] += 1.0 / denom
        for k in (2, 3):
            if len(seq) >= k:
                for key in (f"n{k}_{seq[:k]}", f"c{k}_{seq[-k:]}"):
                    vocab_idx = self.terminal_index.get(key)
                    if vocab_idx is not None:
                        terminal_values[vocab_idx] = 1.0
        values.extend(kmer_values.tolist())
        values.extend(terminal_values.tolist())
        return values

    def transform(self, rows: list[dict[str, object]]) -> np.ndarray:
        return np.asarray([self.transform_one(str(row["sequence_clean"])) for row in rows], dtype=np.float32)


def physchem_matrix(rows: list[dict[str, object]]) -> np.ndarray:
    return np.asarray([sequence_descriptors(str(row["sequence_clean"])) for row in rows], dtype=np.float32)


def manual_feature_matrix(rows: list[dict[str, object]]) -> tuple[np.ndarray, list[str]]:
    matrix, names = pp.build_feature_matrix(rows)
    return matrix.astype(np.float32), [f"manual_{name}" for name in names]


def labels_matrix(rows: list[dict[str, object]]) -> np.ndarray:
    return np.asarray([[int(row[label]) for label in MAIN_LABELS] for row in rows], dtype=np.int32)


def classifier_specs() -> list[tuple[str, object]]:
    specs = [
        (
            "LR",
            OneVsRestClassifier(
                LogisticRegression(max_iter=3000, class_weight="balanced", solver="liblinear", random_state=SEED)
            ),
        ),
        ("SVM", OneVsRestClassifier(LinearSVC(class_weight="balanced", max_iter=10000, random_state=SEED))),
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
                    device="cuda" if torch.cuda.is_available() else "cpu",
                )
            ),
        ),
    ]
    enabled = set(ENABLED_MODELS)
    return [(name, model) for name, model in specs if name in enabled]


def decision_scores(model: object, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(x)
        if isinstance(probs, list):
            return np.vstack([item[:, 1] for item in probs]).T
        return np.asarray(probs)
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(x))
    return np.asarray(model.predict(x), dtype=float)


def predictions_from_scores(model_name: str, scores: np.ndarray) -> np.ndarray:
    if model_name == "SVM":
        return (scores >= 0).astype(np.int32)
    return (scores >= 0.5).astype(np.int32)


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


def scope_rows(
    train_rows: list[dict[str, object]],
    test_rows: list[dict[str, object]],
    scope: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[int], list[int]]:
    if scope == "all":
        train_idx = list(range(len(train_rows)))
        test_idx = list(range(len(test_rows)))
    else:
        train_idx = [idx for idx, row in enumerate(train_rows) if row["length_group"] == scope]
        test_idx = [idx for idx, row in enumerate(test_rows) if row["length_group"] == scope]
    return [train_rows[idx] for idx in train_idx], [test_rows[idx] for idx in test_idx], train_idx, test_idx


def build_feature_matrices(
    feature_set: str,
    scoped_train_rows: list[dict[str, object]],
    scoped_test_rows: list[dict[str, object]],
    train_esm: np.ndarray,
    test_esm: np.ndarray,
    train_idx: list[int],
    test_idx: list[int],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    train_parts = []
    test_parts = []
    names = []
    if "Manual" in feature_set:
        train_manual, manual_names = manual_feature_matrix(scoped_train_rows)
        test_manual, test_manual_names = manual_feature_matrix(scoped_test_rows)
        if manual_names != test_manual_names:
            raise RuntimeError("Manual feature manifests differ between train and test.")
        train_parts.append(train_manual)
        test_parts.append(test_manual)
        names.extend(manual_names)
    if "ESM" in feature_set:
        train_parts.append(train_esm[train_idx])
        test_parts.append(test_esm[test_idx])
        names.extend([f"esm_mean_{idx:03d}" for idx in range(train_esm.shape[1])])
    if "short_style" in feature_set:
        short_style = ShortStyleTransformer([str(row["sequence_clean"]) for row in scoped_train_rows])
        train_parts.append(short_style.transform(scoped_train_rows))
        test_parts.append(short_style.transform(scoped_test_rows))
        names.extend(short_style.names())
    if "formula" in feature_set:
        formula = FormulaTransformer([str(row["sequence_clean"]) for row in scoped_train_rows])
        train_parts.append(formula.transform(scoped_train_rows))
        test_parts.append(formula.transform(scoped_test_rows))
        names.extend(formula.names())
    if "physchem" in feature_set:
        train_parts.append(physchem_matrix(scoped_train_rows))
        test_parts.append(physchem_matrix(scoped_test_rows))
        names.extend(sequence_descriptor_names())
    if not train_parts:
        raise ValueError(f"No feature parts were built for feature set: {feature_set}")
    x_train = np.hstack(train_parts).astype(np.float32)
    x_test = np.hstack(test_parts).astype(np.float32)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)
    return x_train, x_test, names


def evaluate_feature_set(
    scope: str,
    feature_set: str,
    train_rows: list[dict[str, object]],
    test_rows: list[dict[str, object]],
    train_esm: np.ndarray,
    test_esm: np.ndarray,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    scoped_train, scoped_test, train_idx, test_idx = scope_rows(train_rows, test_rows, scope)
    x_train, x_test, feature_names = build_feature_matrices(
        feature_set,
        scoped_train,
        scoped_test,
        train_esm,
        test_esm,
        train_idx,
        test_idx,
    )
    y_train = labels_matrix(scoped_train)
    y_test = labels_matrix(scoped_test)
    summary_rows = []
    label_rows = []
    feature_rows = [
        {
            "scope": scope,
            "feature_set": feature_set,
            "feature_index": idx,
            "feature_name": name,
        }
        for idx, name in enumerate(feature_names)
    ]
    for model_name, model in classifier_specs():
        model.fit(x_train, y_train)
        scores = decision_scores(model, x_test)
        if scores.ndim == 1:
            scores = scores.reshape(-1, 1)
        pred = predictions_from_scores(model_name, scores)
        summary_rows.append(
            {
                "scope": scope,
                "feature_set": feature_set,
                "model": model_name,
                "train_size": len(scoped_train),
                "test_size": len(scoped_test),
                "feature_dim": x_train.shape[1],
                "subset_accuracy": fmt(float(accuracy_score(y_test, pred))),
                "hamming_accuracy": fmt(1.0 - float(hamming_loss(y_test, pred))),
                "micro_f1": fmt(float(f1_score(y_test, pred, average="micro", zero_division=0))),
                "macro_f1": fmt(float(f1_score(y_test, pred, average="macro", zero_division=0))),
                "micro_auroc": fmt(safe_metric(roc_auc_score, y_test, scores, average="micro")),
                "macro_auroc": fmt(safe_metric(roc_auc_score, y_test, scores, average="macro")),
                "micro_auprc": fmt(safe_metric(average_precision_score, y_test, scores, average="micro")),
                "macro_auprc": fmt(safe_metric(average_precision_score, y_test, scores, average="macro")),
            }
        )
        for li, label in enumerate(MAIN_LABELS):
            y_label = y_test[:, li]
            pred_label = pred[:, li]
            score_label = scores[:, li]
            label_rows.append(
                {
                    "scope": scope,
                    "feature_set": feature_set,
                    "model": model_name,
                    "label": label,
                    "train_positive": int(y_train[:, li].sum()),
                    "test_positive": int(y_label.sum()),
                    "test_negative": int((y_label == 0).sum()),
                    "accuracy": fmt(float(accuracy_score(y_label, pred_label))),
                    "balanced_accuracy": fmt(float(balanced_accuracy_score(y_label, pred_label))),
                    "precision": fmt(float(precision_score(y_label, pred_label, zero_division=0))),
                    "recall": fmt(float(recall_score(y_label, pred_label, zero_division=0))),
                    "f1": fmt(float(f1_score(y_label, pred_label, zero_division=0))),
                    "auroc": fmt(safe_metric(roc_auc_score, y_label, score_label)),
                    "auprc": fmt(safe_metric(average_precision_score, y_label, score_label)),
                }
            )
    return summary_rows, label_rows, feature_rows


def validation_summary(
    train_rows: list[dict[str, object]],
    test_rows: list[dict[str, object]],
    train_esm: np.ndarray,
    test_esm: np.ndarray,
) -> dict[str, object]:
    train_sequences = {row["sequence_clean"] for row in train_rows}
    test_sequences = {row["sequence_clean"] for row in test_rows}
    return {
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "train_test_overlap": len(train_sequences & test_sequences),
        "train_embedding_rows": int(train_esm.shape[0]),
        "test_embedding_rows": int(test_esm.shape[0]),
        "embedding_dim": int(train_esm.shape[1]),
        "train_embedding_nan_count": int(np.isnan(train_esm).sum()),
        "test_embedding_nan_count": int(np.isnan(test_esm).sum()),
        "short_train_rows": sum(1 for row in train_rows if row["length_group"] == "short_2_5"),
        "short_test_rows": sum(1 for row in test_rows if row["length_group"] == "short_2_5"),
        "long_train_rows": sum(1 for row in train_rows if row["length_group"] == "long_6_50"),
        "long_test_rows": sum(1 for row in test_rows if row["length_group"] == "long_6_50"),
    }


def write_report(
    validation: dict[str, object],
    summary_rows: list[dict[str, object]],
    label_rows: list[dict[str, object]],
) -> None:
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    best_all = sorted(
        [row for row in summary_rows if row["scope"] == "all"],
        key=lambda row: (float(row["micro_auprc"] or 0), float(row["micro_f1"] or 0)),
        reverse=True,
    )[:10]
    summary_lines = "\n".join(
        f"| {row['scope']} | {row['feature_set']} | {row['model']} | {row['feature_dim']} | {row['test_size']} | {row['micro_auroc']} | {row['micro_auprc']} | {row['micro_f1']} | {row['macro_auprc']} | {row['macro_f1']} |"
        for row in summary_rows
    )
    best_lines = "\n".join(
        f"| {row['feature_set']} | {row['model']} | {row['feature_dim']} | {row['micro_auroc']} | {row['micro_auprc']} | {row['micro_f1']} | {row['subset_accuracy']} |"
        for row in best_all
    )
    label_lines = "\n".join(
        f"| {row['scope']} | {row['feature_set']} | {row['model']} | {row['label']} | {row['test_positive']} | {row['auroc']} | {row['auprc']} | {row['f1']} |"
        for row in label_rows
        if row["scope"] == "all"
    )
    report = f"""# ESM2-8M Feature Benchmark

Generated: {now}

## Setup

- ESM model: `{MODEL_NAME}`.
- Embedding: frozen ESM2 mean pooling over real amino-acid tokens, special tokens and padding excluded.
- Embedding dimension: {validation['embedding_dim']}.
- Dataset: fixed Stage 2 benchmark train/test split.
- Scopes: {', '.join(ENABLED_SCOPES)}.
- Feature sets: {', '.join(ENABLED_FEATURE_SETS)}.
- Models run in this report: {', '.join(ENABLED_MODELS)}.
- Runtime: ESM forward uses CUDA when available; XGBoost is configured with `device="cuda"` when CUDA is available. LR/SVM/RF are sklearn CPU baselines.
- Scalers, motif vocabularies, formula RBF bins, and model parameters are fitted on the training split for each scope only.

## Validation

| Check | Value |
| --- | ---: |
| Train rows | {validation['train_rows']} |
| Test rows | {validation['test_rows']} |
| Train/test sequence overlap | {validation['train_test_overlap']} |
| Train embedding rows | {validation['train_embedding_rows']} |
| Test embedding rows | {validation['test_embedding_rows']} |
| Embedding dim | {validation['embedding_dim']} |
| Train embedding NaN count | {validation['train_embedding_nan_count']} |
| Test embedding NaN count | {validation['test_embedding_nan_count']} |
| Short train/test | {validation['short_train_rows']} / {validation['short_test_rows']} |
| Long train/test | {validation['long_train_rows']} / {validation['long_test_rows']} |

## Best All-Scope Results

| Feature Set | Model | Feature Dim | Micro AUROC | Micro AUPRC | Micro F1 | Subset Accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{best_lines}

## Summary Metrics

| Scope | Feature Set | Model | Feature Dim | Test Size | Micro AUROC | Micro AUPRC | Micro F1 | Macro AUPRC | Macro F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{summary_lines}

## All-Scope Label Metrics

| Scope | Feature Set | Model | Label | Test Positives | AUROC | AUPRC | F1 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
{label_lines}

## Interpretation

- This benchmark intentionally computes ESM2-8M features for short, long, and all peptides, so the role of ESM is tested rather than assumed.
- `short_style_sequence` features are also applied to long peptides through k-mer, terminal, and first/last positional summaries.
- Formula features are embedded through raw elemental counts, normalized ratios, RBF-expanded element counts, exact mass descriptors, and approximate isotope envelopes.
- The final model choice should be based on these comparisons, not on a prior assumption that short and long peptides require separate encoders.
"""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / tagged_name("esm2_8m_feature_benchmark", ".md")).write_text(report, encoding="utf-8")


def main() -> int:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_rows, test_rows = load_rows()
    mean_embeddings, cls_embeddings, sequences = compute_esm_embeddings(train_rows, test_rows)
    expected_sequences = [row["sequence_clean"] for row in train_rows + test_rows]
    if sequences != expected_sequences:
        raise RuntimeError("ESM embedding sequence order does not match train+test row order.")
    train_esm = mean_embeddings[: len(train_rows)]
    test_esm = mean_embeddings[len(train_rows) :]
    validation = validation_summary(train_rows, test_rows, train_esm, test_esm)
    if validation["train_test_overlap"] or validation["embedding_dim"] != 320:
        raise RuntimeError(f"Validation failed: {validation}")
    if validation["train_embedding_nan_count"] or validation["test_embedding_nan_count"]:
        raise RuntimeError(f"Embedding NaN validation failed: {validation}")

    all_summary_rows: list[dict[str, object]] = []
    all_label_rows: list[dict[str, object]] = []
    feature_manifest_rows: list[dict[str, object]] = []
    invalid_scopes = sorted(set(ENABLED_SCOPES) - set(SCOPES))
    invalid_feature_sets = sorted(set(ENABLED_FEATURE_SETS) - set(FEATURE_SETS))
    if invalid_scopes or invalid_feature_sets:
        raise ValueError(f"Invalid scope/filter settings: scopes={invalid_scopes}, feature_sets={invalid_feature_sets}")

    for scope in ENABLED_SCOPES:
        for feature_set in ENABLED_FEATURE_SETS:
            summary_rows, label_rows, feature_rows = evaluate_feature_set(
                scope,
                feature_set,
                train_rows,
                test_rows,
                train_esm,
                test_esm,
            )
            all_summary_rows.extend(summary_rows)
            all_label_rows.extend(label_rows)
            feature_manifest_rows.extend(feature_rows)

    write_csv(
        OUT_DIR / tagged_name("esm2_8m_feature_benchmark_summary_metrics", ".csv"),
        all_summary_rows,
        [
            "scope",
            "feature_set",
            "model",
            "train_size",
            "test_size",
            "feature_dim",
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
        OUT_DIR / tagged_name("esm2_8m_feature_benchmark_label_metrics", ".csv"),
        all_label_rows,
        [
            "scope",
            "feature_set",
            "model",
            "label",
            "train_positive",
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
    # Keep the manifest compact by deduplicating repeated feature names per scope and feature set.
    seen = set()
    compact_manifest = []
    for row in feature_manifest_rows:
        key = (row["scope"], row["feature_set"], row["feature_index"], row["feature_name"])
        if key not in seen:
            seen.add(key)
            compact_manifest.append(row)
    write_csv(
        OUT_DIR / tagged_name("esm2_8m_feature_manifest", ".csv"),
        compact_manifest,
        ["scope", "feature_set", "feature_index", "feature_name"],
    )
    (OUT_DIR / tagged_name("esm2_8m_feature_benchmark_validation", ".json")).write_text(
        json.dumps(validation, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(validation, all_summary_rows, all_label_rows)
    print(f"train_rows={len(train_rows)} test_rows={len(test_rows)} embedding_dim={train_esm.shape[1]}")
    print(OUT_DIR / f"{MODEL_SHORT}_stage2_embeddings.npz")
    print(OUT_DIR / tagged_name("esm2_8m_feature_benchmark_summary_metrics", ".csv"))
    print(OUT_DIR / tagged_name("esm2_8m_feature_benchmark_label_metrics", ".csv"))
    print(REPORT_DIR / tagged_name("esm2_8m_feature_benchmark", ".md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
