"""Classical text and metadata baselines. Owner: Anushka.

Models (``model_name`` in prediction artifacts):

- ``majority``: class-prior dummy classifier (sanity floor).
- ``tfidf_logreg``: statement text only, TF-IDF unigrams+bigrams, multinomial logistic
  regression. Required primary classical baseline.
- ``tfidf_linearsvc``: statement text only, TF-IDF + LinearSVC with sigmoid calibration
  (for probabilities). Optional.
- ``metadata_logreg``: metadata only (speaker, party, state, job, subject, context);
  no statement text and no credit-history counts. Required shortcut diagnostic.
- ``metadata_credit_logreg``: ``metadata_logreg`` features plus own-label-adjusted
  credit-history counts. LEAKAGE DIAGNOSTIC ONLY: the counts are speaker-level snapshots
  that include labels of the speaker's validation/test statements. Never present it as
  "harmless metadata"; report it separately.

Protocol: fit on train only; choose hyperparameters by validation macro-F1 only; then
predict validation and test once with the selected model. The test split is never used
for selection.

Usage::

    python -m liar_shortcut_audit.baselines --config configs/baseline_default.yaml
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import re
import subprocess
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from .data import ADJUSTED_CREDIT_COLUMNS, EXPECTED_SHA256, SPLIT_FILES, load_liar, sha256_file
from .labels import LABELS, NUM_LABELS, id_to_label

MODEL_NAMES: tuple[str, ...] = (
    "majority",
    "tfidf_logreg",
    "tfidf_linearsvc",
    "metadata_logreg",
    "metadata_credit_logreg",
)

# Exactly which input fields each model sees (also documented in DATA_DICTIONARY.md).
MODEL_FIELDS: dict[str, tuple[str, ...]] = {
    "majority": (),
    "tfidf_logreg": ("statement",),
    "tfidf_linearsvc": ("statement",),
    "metadata_logreg": ("speaker", "party", "state", "job", "subject", "context"),
    "metadata_credit_logreg": (
        "speaker", "party", "state", "job", "subject", "context", *ADJUSTED_CREDIT_COLUMNS
    ),
}
LEAKAGE_DIAGNOSTIC_MODELS = frozenset({"metadata_credit_logreg"})

DEFAULT_CONFIG: dict = {
    "data_dir": "data/raw",
    "output_dir": "artifacts/baselines",
    "seed": 42,
    "models": list(MODEL_NAMES),
    "tfidf": {"ngram_range": [1, 2], "min_df": 2, "sublinear_tf": True, "lowercase": True},
    "grid": {
        "C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
        "class_weight": [None, "balanced"],
    },
    "top_features_per_class": 20,
}

_CATEGORICAL = ["speaker", "party", "state", "job"]
_MISSING = "<missing>"


# --------------------------------------------------------------------------- features
def _normalize_category(value: str) -> str:
    value = re.sub(r"\s+", " ", str(value).strip().lower()).strip(" .,;:")
    return value or _MISSING


def _normalize_categoricals(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.apply(lambda col: col.map(_normalize_category))


def _split_subjects(text: str) -> list[str]:
    parts = [p.strip().lower() for p in str(text).split(",")]
    return [p for p in parts if p] or [_MISSING]


def _text_vectorizer(cfg: dict) -> TfidfVectorizer:
    t = cfg["tfidf"]
    return TfidfVectorizer(
        ngram_range=tuple(t["ngram_range"]),
        min_df=t["min_df"],
        sublinear_tf=t["sublinear_tf"],
        lowercase=t["lowercase"],
    )


def _metadata_features(with_credit: bool) -> ColumnTransformer:
    transformers = [
        (
            "categorical",
            make_pipeline(
                FunctionTransformer(_normalize_categoricals, feature_names_out="one-to-one"),
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=2),
            ),
            _CATEGORICAL,
        ),
        (
            "subject",
            CountVectorizer(tokenizer=_split_subjects, token_pattern=None, lowercase=False,
                            binary=True),
            "subject",
        ),
        (
            "context",
            CountVectorizer(ngram_range=(1, 2), min_df=2, binary=True, lowercase=True),
            "context",
        ),
    ]
    if with_credit:
        transformers.append(
            (
                "credit",
                make_pipeline(
                    FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                    StandardScaler(),
                ),
                list(ADJUSTED_CREDIT_COLUMNS),
            )
        )
    return ColumnTransformer(transformers, sparse_threshold=1.0)


def build_model(name: str, cfg: dict, *, C: float = 1.0, class_weight=None) -> Pipeline:
    """Build an unfitted pipeline that takes the loader DataFrame as input."""
    seed = cfg["seed"]
    if name == "majority":
        return Pipeline([("clf", DummyClassifier(strategy="prior"))])
    if name in ("tfidf_logreg", "tfidf_linearsvc"):
        features = ColumnTransformer([("text", _text_vectorizer(cfg), "statement")])
    elif name == "metadata_logreg":
        features = _metadata_features(with_credit=False)
    elif name == "metadata_credit_logreg":
        features = _metadata_features(with_credit=True)
    else:
        raise ValueError(f"Unknown baseline {name!r}; expected one of {MODEL_NAMES}.")

    if name == "tfidf_linearsvc":
        clf = CalibratedClassifierCV(
            LinearSVC(C=C, class_weight=class_weight, random_state=seed, max_iter=10000),
            method="sigmoid",
            cv=5,
        )
    else:
        clf = LogisticRegression(C=C, class_weight=class_weight, max_iter=5000,
                                 random_state=seed)
    return Pipeline([("features", features), ("clf", clf)])


# --------------------------------------------------------------------------- metrics
def compute_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> dict:
    """Basic six-class metrics for baseline logging.

    Ishaan's evaluation.py is the authoritative metric implementation for the report;
    these numbers are for model selection and the baseline log.
    """
    y_true, y_pred = np.asarray(list(y_true)), np.asarray(list(y_pred))
    labels = list(range(NUM_LABELS))
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                   zero_division=0)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "per_class": {
            LABELS[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                        "support": int(support[i])}
            for i in labels
        },
        "confusion_matrix": {
            "labels": list(LABELS),
            "rows_gold_cols_pred": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        },
    }


# --------------------------------------------------------------------------- artifacts
def prediction_records(df: pd.DataFrame, proba: np.ndarray, model_name: str, seed: int,
                       include_gold: bool = True) -> list[dict]:
    """Prediction-artifact records (draft schema in docs/INTERFACES.md)."""
    if proba.shape != (len(df), NUM_LABELS):
        raise ValueError(f"Expected probabilities of shape ({len(df)}, {NUM_LABELS}).")
    pred = proba.argmax(axis=1)
    records = []
    for example_id, split, gold, p_row, pred_id in zip(
        df["example_id"], df["split"], df["label"], proba, pred, strict=True
    ):
        records.append({
            "example_id": str(example_id),
            "gold_label": gold if include_gold else None,
            "predicted_label": id_to_label(int(pred_id)),
            "probabilities": [round(float(x), 6) for x in p_row],
            "model_name": model_name,
            "split": split,
            "seed": seed,
        })
    return records


def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records)


def _git_state() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "src", "configs"],
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {"commit": commit, "dirty_src_or_configs": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty_src_or_configs": None}


def _top_features(model: Pipeline, k: int) -> dict[str, list[list]]:
    names = model.named_steps["features"].get_feature_names_out()
    coef = model.named_steps["clf"].coef_
    return {
        LABELS[c]: [[str(names[j]).split("__", 1)[-1], round(float(coef[c, j]), 4)]
                    for j in np.argsort(coef[c])[::-1][:k]]
        for c in range(coef.shape[0])
    }


# --------------------------------------------------------------------------- training
def select_and_fit(name: str, train: pd.DataFrame, validation: pd.DataFrame, cfg: dict
                   ) -> tuple[Pipeline, dict, list[dict]]:
    """Fit on train for every grid point; keep the best by validation macro-F1.

    Ties are broken by grid order (first wins), so selection is deterministic.
    """
    if set(train["label_id"]) != set(range(NUM_LABELS)):
        raise ValueError("Training data must contain all six labels.")
    grid = ([{}] if name == "majority" else
            [{"C": c, "class_weight": w}
             for c, w in itertools.product(cfg["grid"]["C"], cfg["grid"]["class_weight"])])
    best, best_params, best_score, history = None, None, -1.0, []
    for params in grid:
        model = build_model(name, cfg, **params).fit(train, train["label_id"])
        score = compute_metrics(validation["label_id"], model.predict(validation))["macro_f1"]
        history.append({**params, "validation_macro_f1": round(score, 6)})
        if score > best_score:
            best, best_params, best_score = model, params, score
    return best, best_params, history


def run_baseline(name: str, splits: dict[str, pd.DataFrame], cfg: dict, out_dir: Path) -> dict:
    start = time.perf_counter()
    model, params, history = select_and_fit(name, splits["train"], splits["validation"], cfg)
    seed = cfg["seed"]
    model_dir = out_dir / name / f"seed{seed}"
    summary = {
        "model_name": name,
        "seed": seed,
        "task": "six-class",
        "fields_used": list(MODEL_FIELDS[name]),
        "leakage_diagnostic": name in LEAKAGE_DIAGNOSTIC_MODELS,
        "selection": "validation macro-F1 (train-only fit; test never used for selection)",
        "selected_hyperparameters": params,
        "validation_grid": history,
        "metrics": {},
        "prediction_files": {},
    }
    for split in ("validation", "test"):
        df = splits[split]
        proba = model.predict_proba(df)
        if list(model.classes_) != list(range(NUM_LABELS)):
            raise RuntimeError(f"Unexpected class order {model.classes_}.")
        path = model_dir / f"predictions_{split}.jsonl"
        write_jsonl(prediction_records(df, proba, name, seed), path)
        summary["metrics"][split] = compute_metrics(df["label_id"], proba.argmax(axis=1))
        summary["prediction_files"][split] = path.as_posix()
    if name in ("tfidf_logreg", "metadata_logreg", "metadata_credit_logreg"):
        summary["top_features"] = _top_features(model, cfg["top_features_per_class"])
    summary["fit_seconds"] = round(time.perf_counter() - start, 1)
    (model_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_config(path: Path | None) -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if path is not None:
        import yaml  # local import: only the CLI needs PyYAML

        overrides = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(value)
            else:
                cfg[key] = value
    unknown = set(cfg["models"]) - set(MODEL_NAMES)
    if unknown:
        raise ValueError(f"Unknown models in config: {sorted(unknown)}")
    return cfg


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train classical LIAR baselines.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.models:
        cfg["models"] = args.models
    data_dir, out_dir = Path(cfg["data_dir"]), Path(cfg["output_dir"])
    splits = load_liar(data_dir)

    run_info = {
        "config": cfg,
        "git": _git_state(),
        "data_sha256_matches_v1_0": {
            s: sha256_file(data_dir / SPLIT_FILES[s]) == EXPECTED_SHA256[s] for s in SPLIT_FILES
        },
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "platform": platform.platform(),
        "results": {},
    }
    for name in cfg["models"]:
        summary = run_baseline(name, splits, cfg, out_dir)
        run_info["results"][name] = {
            split: {k: round(summary["metrics"][split][k], 4)
                    for k in ("accuracy", "macro_f1", "macro_precision", "macro_recall")}
            for split in ("validation", "test")
        } | {"selected": summary["selected_hyperparameters"],
             "leakage_diagnostic": summary["leakage_diagnostic"]}
        print(f"{name:24s} selected={summary['selected_hyperparameters']} "
              f"val_macroF1={summary['metrics']['validation']['macro_f1']:.4f} "
              f"test_macroF1={summary['metrics']['test']['macro_f1']:.4f} "
              f"test_acc={summary['metrics']['test']['accuracy']:.4f} "
              f"({summary['fit_seconds']}s)", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"run_summary_seed{cfg['seed']}.json").write_text(
        json.dumps(run_info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
