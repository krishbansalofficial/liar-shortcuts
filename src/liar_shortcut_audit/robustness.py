"""Named-entity masking and speaker-disjoint stress tests. Owner: Ishaan.

Protocol: docs/ROBUSTNESS_PROTOCOL.md. Lexical probes live in probes.py (Krish).

Entity masking (models frozen; only the test text changes):
    python -m liar_shortcut_audit.robustness mask --data-dir data/raw --allow-test \
        --bundles artifacts/roberta_s42 artifacts/roberta_s43 artifacts/roberta_s44 \
        --out-dir artifacts/robustness/masking

Speaker-disjoint stress test for the classical models, with a pooled random-split control:
    python -m liar_shortcut_audit.robustness speaker --data-dir data/raw \
        --out-dir artifacts/robustness/speaker_disjoint

RoBERTa on one speaker-disjoint split (needs a GPU and the roberta-base weights):
    python -m liar_shortcut_audit.robustness speaker-roberta --data-dir data/raw \
        --split-seed 42 --out-dir artifacts/robustness/speaker_disjoint

Official-test results by whether the speaker appears in train:
    python -m liar_shortcut_audit.robustness seen-unseen --data-dir data/raw \
        --predictions artifacts/baselines artifacts/predictions \
        --out-dir artifacts/robustness/seen_unseen
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .baselines import build_model, load_config, prediction_records, select_and_fit, write_jsonl
from .evaluation import (
    compute_metrics,
    find_prediction_files,
    load_predictions,
)
from .labels import LABELS, label_to_id

# Entity types that name a person, group, place, organization or titled thing. Numbers, dates,
# money and percentages stay: they carry the content of a claim, not an identity.
MASKED_TYPES: tuple[str, ...] = (
    "PERSON", "NORP", "FAC", "ORG", "GPE", "LOC",
    "PRODUCT", "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE",
)
SPACY_MODEL = "en_core_web_sm"
SCHEMES: tuple[str, ...] = ("speaker-disjoint", "pooled-random")
STRESS_MODELS: tuple[str, ...] = ("majority", "tfidf_logreg", "metadata_logreg")
DEFAULT_SPLIT_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
N_FOLDS = 10

PredictFn = Callable[[list[str]], np.ndarray]


# --------------------------------------------------------------------------- entity masking
def mask_text(text: str, spans: Sequence[tuple[int, int, str]]) -> str:
    """Replace each (start, end, type) span with ``[TYPE]``. Spans must not overlap."""
    previous_start = len(text)
    for start, end, kind in sorted(spans, reverse=True):
        if not 0 <= start < end <= previous_start:
            raise ValueError(f"Invalid or overlapping span ({start}, {end}) in {text!r}.")
        text = text[:start] + f"[{kind}]" + text[end:]
        previous_start = start
    return text


def mask_entities(texts: Sequence[str], nlp) -> pd.DataFrame:
    """One row per text: original, masked, the masked entities and whether anything changed."""
    rows = []
    for text, doc in zip(texts, nlp.pipe(list(texts)), strict=True):
        ents = [e for e in doc.ents if e.label_ in MASKED_TYPES]
        masked = mask_text(text, [(e.start_char, e.end_char, e.label_) for e in ents])
        rows.append({
            "original": text,
            "masked": masked,
            "entities": [[text[e.start_char:e.end_char], e.label_] for e in ents],
            "changed": masked != text,
        })
    return pd.DataFrame(rows, columns=["original", "masked", "entities", "changed"])


def compare_masked(gold: np.ndarray, orig: np.ndarray, masked: np.ndarray) -> dict:
    """Original vs masked metrics and flip rate for one set of rows."""
    before = compute_metrics(gold, orig.argmax(1))
    after = compute_metrics(gold, masked.argmax(1))
    return {
        "n": len(gold),
        "original_macro_f1": before["macro_f1"],
        "masked_macro_f1": after["macro_f1"],
        "delta_macro_f1": before["macro_f1"] - after["macro_f1"],
        "original_accuracy": before["accuracy"],
        "masked_accuracy": after["accuracy"],
        "delta_accuracy": before["accuracy"] - after["accuracy"],
        "flip_rate": float((orig.argmax(1) != masked.argmax(1)).mean()),
        "per_class_f1_delta": {
            c: before["per_class"][c]["f1"] - after["per_class"][c]["f1"] for c in LABELS
        },
    }


def representative_errors(df: pd.DataFrame, pairs: pd.DataFrame, orig: np.ndarray,
                          masked: np.ndarray, k: int = 10) -> list[dict]:
    """Rows that were right before masking and wrong after, largest gold-probability drop first."""
    gold = df["label_id"].to_numpy()
    lost = np.flatnonzero((orig.argmax(1) == gold) & (masked.argmax(1) != gold))
    drop = orig[lost, gold[lost]] - masked[lost, gold[lost]]
    return [
        {
            "example_id": str(df["example_id"].iloc[i]),
            "original": pairs["original"].iloc[i],
            "masked": pairs["masked"].iloc[i],
            "gold": LABELS[gold[i]],
            "prediction_after_masking": LABELS[int(masked[i].argmax())],
            "gold_probability_drop": round(float(orig[i, gold[i]] - masked[i, gold[i]]), 4),
        }
        for i in lost[np.argsort(-drop, kind="stable")][:k]
    ]


def write_audit_sample(df: pd.DataFrame, pairs: pd.DataFrame, path: Path,
                       n: int = 50, seed: int = 0) -> None:
    """Random statements (changed or not, so misses are visible) with blank reviewer columns."""
    rows = np.sort(np.random.default_rng(seed).choice(len(df), min(n, len(df)), replace=False))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["example_id", "original", "masked", "entities",
                         "missed_entities", "wrong_masks", "notes"])
        for i in rows:
            writer.writerow([
                df["example_id"].iloc[i], pairs["original"].iloc[i], pairs["masked"].iloc[i],
                json.dumps(pairs["entities"].iloc[i], ensure_ascii=False), "", "", "",
            ])


def run_masking(df: pd.DataFrame, models: dict[str, tuple[PredictFn, int]], nlp,
                out_dir: Path) -> dict:
    """models: unique key -> (predict_proba over statements, seed)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = df.reset_index(drop=True)
    pairs = mask_entities(df["statement"].tolist(), nlp)
    pairs.insert(0, "example_id", df["example_id"])
    write_jsonl(pairs.to_dict("records"), out_dir / "pairs.jsonl")
    write_audit_sample(df, pairs, out_dir / "audit_sample.csv")

    changed = pairs["changed"].to_numpy(dtype=bool)
    gold = df["label_id"].to_numpy()
    type_counts: dict[str, int] = {}
    for entities in pairs["entities"]:
        for _, kind in entities:
            type_counts[kind] = type_counts.get(kind, 0) + 1
    summary: dict = {
        "split": str(df["split"].iloc[0]),
        "n": len(df),
        "n_changed": int(changed.sum()),
        "masked_types": list(MASKED_TYPES),
        "entity_counts": dict(sorted(type_counts.items(), key=lambda kv: -kv[1])),
        "results": {},
    }
    for key, (predict, seed) in models.items():
        name = re.sub(r"_s\d+$", "", key)
        orig = predict(pairs["original"].tolist())
        masked = predict(pairs["masked"].tolist())
        for suffix, proba in (("original", orig), ("masked", masked)):
            records = prediction_records(
                df.assign(split=f"{df['split'].iloc[0]}-{suffix}"), proba, name, seed
            )
            write_jsonl(records, out_dir / key / f"{suffix}.jsonl")
        summary["results"][key] = {
            "model_name": name,
            "seed": seed,
            "all": compare_masked(gold, orig, masked),
            "changed_only": compare_masked(gold[changed], orig[changed], masked[changed])
            if changed.any() else None,
        }
        errors = representative_errors(df, pairs, orig, masked)
        (out_dir / key / "errors.json").write_text(
            json.dumps(errors, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# --------------------------------------------------------------------------- speaker-disjoint
def speaker_groups(df: pd.DataFrame) -> pd.Series:
    """Normalized speaker per row. A row with no speaker forms its own group."""
    speaker = df["speaker"].str.lower().str.split().str.join(" ")
    return speaker.where(speaker != "", "<missing>::" + df["example_id"].astype(str))


def make_split(pool: pd.DataFrame, scheme: str, seed: int) -> dict[str, pd.DataFrame]:
    """Split the pooled data about 80/10/10, stratified by label.

    ``speaker-disjoint`` keeps every speaker inside one partition. ``pooled-random`` ignores
    speakers and is the control: it shares the pooling and sizes, so the gap between the two
    reflects holding speakers out.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"Unknown scheme {scheme!r}; expected one of {SCHEMES}.")
    pool = pool.reset_index(drop=True)
    if scheme == "speaker-disjoint":
        splitter = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        folds = splitter.split(pool, pool["label_id"], speaker_groups(pool))
    else:
        splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
        folds = splitter.split(pool, pool["label_id"])
    held_out = [index for _, index in folds]
    assignment = np.full(len(pool), "train", dtype=object)
    assignment[held_out[0]] = "test"
    assignment[held_out[1]] = "validation"
    splits = {
        name: pool[assignment == name].assign(split=name).reset_index(drop=True)
        for name in ("train", "validation", "test")
    }
    if scheme == "speaker-disjoint":
        check_disjoint(splits)
    return splits


def check_disjoint(splits: dict[str, pd.DataFrame]) -> None:
    groups = {name: set(speaker_groups(df)) for name, df in splits.items()}
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = groups[a] & groups[b]
            if shared:
                raise ValueError(f"Speakers in both {a} and {b}: {sorted(shared)[:5]}")


def describe_split(splits: dict[str, pd.DataFrame]) -> dict:
    train_speakers = set(speaker_groups(splits["train"]))
    out = {}
    for name, df in splits.items():
        groups = speaker_groups(df)
        out[name] = {
            "rows": len(df),
            "speakers": int(groups.nunique()),
            "missing_speaker_rows": int((df["speaker"] == "").sum()),
            "label_share": {c: round(float((df["label"] == c).mean()), 4) for c in LABELS},
            "rows_with_speaker_in_train": int(groups.isin(train_speakers).sum()),
            "largest_speaker_share": round(float(groups.value_counts().iloc[0] / len(df)), 4),
        }
    return out


def run_speaker_stress(pool: pd.DataFrame, cfg: dict, out_dir: Path,
                       seeds: Sequence[int] = DEFAULT_SPLIT_SEEDS,
                       models: Sequence[str] = STRESS_MODELS) -> dict:
    """Select on each split's validation partition, then predict its test partition once."""
    runs = []
    descriptions = {}
    for seed in seeds:
        for scheme in SCHEMES:
            splits = make_split(pool, scheme, seed)
            descriptions[f"{scheme}/seed{seed}"] = describe_split(splits)
            for name in models:
                model, params, _ = select_and_fit(
                    name, splits["train"], splits["validation"], {**cfg, "seed": seed}
                )
                proba = model.predict_proba(splits["test"])
                records = prediction_records(
                    splits["test"].assign(split=f"{scheme}-test"), proba, name, seed
                )
                write_jsonl(records, out_dir / scheme / name / f"seed{seed}.jsonl")
                metrics = compute_metrics(splits["test"]["label_id"], proba.argmax(1))
                runs.append({"scheme": scheme, "model_name": name, "seed": seed,
                             "selected": params, **metrics})
                print(f"{scheme:17s} seed={seed} {name:16s} "
                      f"test_macroF1={metrics['macro_f1']:.4f}", flush=True)

    aggregated = []
    for scheme in SCHEMES:
        for name in models:
            items = [r for r in runs if r["scheme"] == scheme and r["model_name"] == name]
            row = {"scheme": scheme, "model_name": name, "seeds": list(seeds)}
            for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
                values = np.array([r[metric] for r in items])
                row[metric] = float(values.mean())
                row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else None
            aggregated.append(row)
    summary = {"n_pool": len(pool), "splits": descriptions, "aggregated": aggregated,
               "runs": runs}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_roberta_on_split(pool: pd.DataFrame, scheme: str, split_seed: int, config: dict,
                           data_dir: Path, out_dir: Path) -> dict:
    """Run Krish's training loop unchanged, feeding it a custom split instead of the official one."""
    from . import train_transformer
    from .inference import ModelBundle, export_predictions

    splits = make_split(pool, scheme, split_seed)
    run_dir = out_dir / scheme / "roberta" / f"split{split_seed}_seed{config['seed']}"
    original = train_transformer.load_liar_split
    train_transformer.load_liar_split = lambda name, _data_dir: splits[name]
    try:
        train_transformer.train(config, data_dir, run_dir / "bundle")
    finally:
        train_transformer.load_liar_split = original
    bundle = ModelBundle.load(run_dir / "bundle")
    path = run_dir / "test.jsonl"
    export_predictions(bundle, splits["test"].assign(split=f"{scheme}-test"),
                       f"{scheme}-test", path)
    records = load_predictions(path)
    metrics = compute_metrics(
        [label_to_id(r["gold_label"]) for r in records],
        [label_to_id(r["predicted_label"]) for r in records],
    )
    result = {"scheme": scheme, "split_seed": split_seed, "seed": config["seed"],
              "split": describe_split(splits), **metrics}
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# --------------------------------------------------------------------------- seen vs unseen
def seen_unseen(test: pd.DataFrame, train: pd.DataFrame, files: Sequence[Path],
                out_dir: Path) -> dict:
    """Score existing official-test predictions separately for seen and unseen speakers."""
    seen = speaker_groups(test).isin(set(speaker_groups(train)))
    seen_by_id = dict(zip(test["example_id"], seen))
    subsets = {}
    for label, mask in (("seen", seen), ("unseen", ~seen)):
        part = test[mask]
        subsets[label] = {
            "n": len(part),
            "label_share": {c: round(float((part["label"] == c).mean()), 4) for c in LABELS},
        }
    results = []
    for file in files:
        records = load_predictions(file)
        if records[0]["split"] != "test":
            continue
        if {r["example_id"] for r in records} != set(seen_by_id):
            raise ValueError(f"{file}: IDs do not match the official test split.")
        entry = {k: records[0][k] for k in ("model_name", "seed")}
        for label, want in (("seen", True), ("unseen", False)):
            part = [r for r in records if seen_by_id[r["example_id"]] == want]
            metrics = compute_metrics(
                [label_to_id(r["gold_label"]) for r in part],
                [label_to_id(r["predicted_label"]) for r in part],
            )
            entry[label] = {k: metrics[k] for k in ("n", "accuracy", "macro_f1")}
        results.append(entry)
    summary = {"subsets": subsets, "results": results}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# --------------------------------------------------------------------------- plots
def plot_pairs(names: Sequence[str], series: dict[str, tuple[Sequence[float], Sequence[float]]],
               path: Path, xlabel: str) -> None:
    """Grouped horizontal bars. series: legend label -> (values, standard deviations)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#257de0", "#f47230", "#00b894"]
    height = 0.76 / len(series)
    fig, ax = plt.subplots(figsize=(7.5, 0.35 * len(names) * len(series) + 1.6))
    positions = np.arange(len(names))
    top = 0.0
    for k, (label, (values, errors)) in enumerate(series.items()):
        y = positions + (k - (len(series) - 1) / 2) * height
        ax.barh(y, values, height=height * 0.9, color=colors[k], label=label)
        for yy, value, err in zip(y, values, errors):
            if err:
                ax.errorbar(value, yy, xerr=err, color="#191919", capsize=2, linewidth=1)
            ax.text(value + (err or 0) + 0.004, yy, f"{value:.3f}", va="center", fontsize=8)
            top = max(top, value + (err or 0))
    ax.set_yticks(positions, names)
    ax.invert_yaxis()
    ax.set_xlim(0, top * 1.16)
    ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=len(series))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Robustness stress tests.")
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    common.add_argument("--out-dir", type=Path, required=True)
    common.add_argument("--config", type=Path, help="baseline or RoBERTa YAML config")

    mask = sub.add_parser("mask", parents=[common])
    mask.add_argument("--split", default="test")
    mask.add_argument("--bundles", type=Path, nargs="*", default=[])
    mask.add_argument("--allow-test", action="store_true",
                      help="required for the test split; only after models are frozen")
    speaker = sub.add_parser("speaker", parents=[common])
    speaker.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SPLIT_SEEDS))
    roberta = sub.add_parser("speaker-roberta", parents=[common])
    roberta.add_argument("--scheme", choices=SCHEMES, default="speaker-disjoint")
    roberta.add_argument("--split-seed", type=int, default=42)
    roberta.add_argument("--seed", type=int, help="override the training seed")
    subset = sub.add_parser("seen-unseen", parents=[common])
    subset.add_argument("--predictions", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)

    from .data import SPLITS, load_liar, load_liar_split

    if args.command == "mask":
        if args.split == "test" and not args.allow_test:
            parser.error("Masking test needs --allow-test (models must be frozen first).")
        import spacy

        from .inference import ModelBundle
        from .probes import TFIDF_SELECTED

        nlp = spacy.load(SPACY_MODEL)
        models: dict[str, tuple[PredictFn, int]] = {}
        for path in args.bundles:
            bundle = ModelBundle.load(path)
            seed = bundle.metadata["seed"]
            models[f"{bundle.metadata['model_name']}_s{seed}"] = (bundle.predict_proba, seed)
        cfg = load_config(args.config or Path("configs/baseline_default.yaml"))
        train = load_liar_split("train", args.data_dir)
        tfidf = build_model("tfidf_logreg", cfg, **TFIDF_SELECTED).fit(train, train["label_id"])
        models["tfidf_logreg"] = (
            lambda texts: tfidf.predict_proba(pd.DataFrame({"statement": texts})), cfg["seed"]
        )
        summary = run_masking(load_liar_split(args.split, args.data_dir), models, nlp,
                              args.out_dir)
        summary["spacy"] = {"spacy": spacy.__version__, "model": SPACY_MODEL,
                            "model_version": nlp.meta["version"]}
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2),
                                                   encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return

    splits = load_liar(args.data_dir)
    pool = pd.concat([splits[s] for s in SPLITS], ignore_index=True)
    if args.command == "speaker":
        cfg = load_config(args.config or Path("configs/baseline_default.yaml"))
        summary = run_speaker_stress(pool, cfg, args.out_dir, args.seeds)
        print(json.dumps(summary["aggregated"], indent=2))
    elif args.command == "speaker-roberta":
        from .train_transformer import load_config as load_roberta_config

        config = load_roberta_config(args.config or Path("configs/roberta_base.yaml"))
        if args.seed is not None:
            config["seed"] = args.seed
        result = train_roberta_on_split(pool, args.scheme, args.split_seed, config,
                                        args.data_dir, args.out_dir)
        print(json.dumps({k: result[k] for k in ("scheme", "accuracy", "macro_f1")}))
    else:
        files = find_prediction_files(args.predictions)
        summary = seen_unseen(splits["test"], splits["train"], files, args.out_dir)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
