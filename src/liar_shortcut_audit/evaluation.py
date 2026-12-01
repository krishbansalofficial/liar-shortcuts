"""Authoritative metrics for saved prediction files. Owner: Ishaan.

Reads JSONL files in the prediction-artifact schema (docs/INTERFACES.md), validates them,
and reports accuracy, macro precision/recall/F1, per-class metrics and the six-class
confusion matrix. Every result names its model, split and seed. Nothing is trained here.

    python -m liar_shortcut_audit.evaluation \
        --predictions artifacts/baselines artifacts/predictions \
        --data-dir data/raw --out-dir artifacts/evaluation
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .labels import LABELS, NUM_LABELS, label_to_id

REQUIRED_KEYS = (
    "example_id",
    "gold_label",
    "predicted_label",
    "probabilities",
    "model_name",
    "split",
    "seed",
)
OFFICIAL_SPLITS = ("validation", "test")
SUMMARY_METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
# Baseline files round probabilities to 6 decimals.
_TOL = 1e-4


class PredictionError(ValueError):
    """Raised when a prediction file breaks the shared schema."""


def validate_records(records: Sequence[dict], source: str = "predictions") -> None:
    if not records:
        raise PredictionError(f"{source}: no records.")
    seen: set[str] = set()
    for i, rec in enumerate(records, start=1):
        where = f"{source}:{i}"
        missing = [k for k in REQUIRED_KEYS if k not in rec]
        if missing:
            raise PredictionError(f"{where}: missing keys {missing}.")
        for key in ("gold_label", "predicted_label"):
            if rec[key] not in LABELS:
                raise PredictionError(f"{where}: {key} {rec[key]!r} is not a LIAR label.")
        proba = rec["probabilities"]
        if len(proba) != NUM_LABELS or not all(math.isfinite(p) and p >= 0 for p in proba):
            raise PredictionError(f"{where}: need {NUM_LABELS} finite, non-negative values.")
        if abs(sum(proba) - 1.0) > _TOL:
            raise PredictionError(f"{where}: probabilities sum to {sum(proba):.6f}, not 1.")
        if proba[label_to_id(rec["predicted_label"])] < max(proba) - _TOL:
            raise PredictionError(f"{where}: predicted_label is not the most probable class.")
        if rec["example_id"] in seen:
            raise PredictionError(f"{where}: duplicate example_id {rec['example_id']}.")
        seen.add(rec["example_id"])
    for key in ("model_name", "split", "seed"):
        values = {rec[key] for rec in records}
        if len(values) != 1:
            raise PredictionError(f"{source}: mixed {key} values {sorted(map(str, values))}.")


def load_predictions(path: Path | str) -> list[dict]:
    path = Path(path)
    with open(path, encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    validate_records(records, path.as_posix())
    return records


def compute_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> dict:
    """Six-class metrics. Macro averages always cover all six labels."""
    y_true, y_pred = np.asarray(list(y_true)), np.asarray(list(y_pred))
    if len(y_true) == 0 or y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must be non-empty and the same length.")
    ids = list(range(NUM_LABELS))
    if not set(y_true.tolist()) | set(y_pred.tolist()) <= set(ids):
        raise ValueError(f"Label ids must be in 0..{NUM_LABELS - 1}.")
    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, labels=ids, zero_division=0)
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "per_class": {
            LABELS[i]: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(support[i]),
            }
            for i in ids
        },
        "confusion_matrix": {
            "labels": list(LABELS),
            "rows_gold_cols_pred": confusion_matrix(y_true, y_pred, labels=ids).tolist(),
        },
    }


def evaluate_records(records: Sequence[dict]) -> dict:
    validate_records(records)
    first = records[0]
    metrics = compute_metrics(
        [label_to_id(r["gold_label"]) for r in records],
        [label_to_id(r["predicted_label"]) for r in records],
    )
    return {k: first[k] for k in ("model_name", "split", "seed")} | metrics


def check_against_gold(records: Sequence[dict], gold: dict[str, str], source: str) -> None:
    """Require exactly the split's example IDs, each with the dataset's gold label."""
    ids = {r["example_id"] for r in records}
    if ids != set(gold):
        raise PredictionError(
            f"{source}: ID mismatch ({len(set(gold) - ids)} missing, "
            f"{len(ids - set(gold))} unexpected)."
        )
    wrong = [r["example_id"] for r in records if gold[r["example_id"]] != r["gold_label"]]
    if wrong:
        raise PredictionError(f"{source}: gold labels differ from the dataset for {wrong[:5]}.")


def find_prediction_files(paths: Iterable[Path | str]) -> list[Path]:
    """JSONL files under the given paths whose first record has the prediction keys."""
    found: set[Path] = set()
    for path in map(Path, paths):
        if not path.exists():
            raise FileNotFoundError(path)
        for file in [path] if path.is_file() else path.rglob("*.jsonl"):
            with open(file, encoding="utf-8") as fh:
                line = fh.readline()
            if line.strip() and set(REQUIRED_KEYS) <= set(json.loads(line)):
                found.add(file)
    return sorted(found)


def aggregate_seeds(results: Sequence[dict]) -> list[dict]:
    """Mean and sample standard deviation across seeds, per (model_name, split)."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for res in results:
        groups.setdefault((res["model_name"], res["split"]), []).append(res)
    rows = []
    for (model, split), items in sorted(groups.items()):
        seeds = sorted(r["seed"] for r in items)
        if len(set(seeds)) != len(seeds):
            raise PredictionError(f"{model}/{split}: the same seed appears twice.")
        if len({r["n"] for r in items}) != 1:
            raise PredictionError(f"{model}/{split}: seeds cover different example counts.")
        row = {"model_name": model, "split": split, "seeds": seeds, "n": items[0]["n"]}
        for name in SUMMARY_METRICS:
            values = np.array([r[name] for r in items])
            row[name] = float(values.mean())
            row[f"{name}_std"] = float(values.std(ddof=1)) if len(values) > 1 else None
        row["per_class_f1"] = {
            label: float(np.mean([r["per_class"][label]["f1"] for r in items])) for label in LABELS
        }
        rows.append(row)
    return rows


def format_value(mean: float, std: float | None = None) -> str:
    return f"{mean:.3f}" if std is None else f"{mean:.3f} +/- {std:.3f}"


def markdown_table(header: Sequence[str], rows: Iterable[Sequence]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def summary_markdown(aggregated: Sequence[dict]) -> str:
    parts = []
    for split in sorted({r["split"] for r in aggregated}, reverse=True):
        rows = sorted(
            (r for r in aggregated if r["split"] == split), key=lambda r: -r["macro_f1"]
        )
        parts.append(f"### Overall metrics, {split} split\n")
        parts.append(
            markdown_table(
                ["Model", "Seeds", "n", "Accuracy", "Macro P", "Macro R", "Macro F1"],
                [
                    [r["model_name"], ", ".join(map(str, r["seeds"])), r["n"]]
                    + [format_value(r[m], r[f"{m}_std"]) for m in SUMMARY_METRICS]
                    for r in rows
                ],
            )
        )
        parts.append(f"### Per-class F1, {split} split (mean over seeds)\n")
        parts.append(
            markdown_table(
                ["Model", *LABELS],
                [
                    [r["model_name"], *(f"{r['per_class_f1'][c]:.3f}" for c in LABELS)]
                    for r in rows
                ],
            )
        )
    return "\n".join(parts)


def plot_confusion(result: dict, path: Path) -> None:
    """Row-normalized confusion matrix with raw counts. Needs matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    counts = np.array(result["confusion_matrix"]["rows_gold_cols_pred"])
    share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#257de0", "#0d366b"])
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    image = ax.imshow(share, cmap=cmap, vmin=0, vmax=max(0.5, float(share.max())))
    for i in range(NUM_LABELS):
        for j in range(NUM_LABELS):
            dark = share[i, j] > 0.28
            ax.text(j, i, str(counts[i, j]), ha="center", va="center", fontsize=9,
                    color="#ffffff" if dark else "#191919")
    ax.set_xticks(range(NUM_LABELS), LABELS, rotation=35, ha="right")
    ax.set_yticks(range(NUM_LABELS), LABELS)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Gold label")
    ax.set_title(f"{result['model_name']}, {result['split']}, seed {result['seed']}", fontsize=10)
    fig.colorbar(image, ax=ax, label="Share of gold row", fraction=0.046)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_macro_f1(aggregated: Sequence[dict], path: Path, split: str = "test") -> None:
    """Horizontal bars of macro-F1 per model; whiskers show seed standard deviation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sorted((r for r in aggregated if r["split"] == split), key=lambda r: r["macro_f1"])
    names = [r["model_name"] for r in rows]
    values = [r["macro_f1"] for r in rows]
    errors = [r["macro_f1_std"] or 0.0 for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(rows) + 1.2))
    ax.barh(names, values, height=0.6, color="#257de0")
    for y, (value, err) in enumerate(zip(values, errors)):
        if err:
            ax.errorbar(value, y, xerr=err, color="#191919", capsize=3, linewidth=1)
        ax.text(value + err + 0.006, y, f"{value:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, max(v + e for v, e in zip(values, errors)) * 1.18)
    ax.set_xlabel(f"Macro-F1, {split} split")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluate_files(files: Sequence[Path], data_dir: Path | None = None) -> list[dict]:
    """Evaluate official validation/test prediction files; other splits are skipped."""
    gold: dict[str, dict[str, str]] = {}
    results = []
    for file in files:
        records = load_predictions(file)
        split = records[0]["split"]
        if split not in OFFICIAL_SPLITS:
            continue
        if data_dir is not None:
            if split not in gold:
                from .data import load_liar_split

                df = load_liar_split(split, data_dir)
                gold[split] = dict(zip(df["example_id"], df["label"]))
            check_against_gold(records, gold[split], file.as_posix())
        results.append(evaluate_records(records) | {"source": file.as_posix()})
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved prediction files.")
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    parser.add_argument("--data-dir", type=Path, help="also verify IDs and gold labels")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/evaluation"))
    parser.add_argument("--figures-dir", type=Path, help="write plots (needs matplotlib)")
    args = parser.parse_args(argv)

    results = evaluate_files(find_prediction_files(args.predictions), args.data_dir)
    if not results:
        parser.error("No validation or test prediction files found.")
    aggregated = aggregate_seeds(results)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "metrics.json").write_text(
        json.dumps({"per_file": results, "aggregated": aggregated}, indent=2), encoding="utf-8"
    )
    summary = summary_markdown(aggregated)
    (args.out_dir / "summary.md").write_text(summary, encoding="utf-8")
    if args.figures_dir:
        plot_macro_f1(aggregated, args.figures_dir / "test_macro_f1.png")
        for res in results:
            if res["split"] == "test" and res["seed"] == 42:
                plot_confusion(res, args.figures_dir / f"confusion_{res['model_name']}.png")
    print(summary)


if __name__ == "__main__":
    main()
