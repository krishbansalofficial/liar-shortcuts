"""Controlled lexical / cue-word probes. Owner: Krish (moved from Ishaan, 2026-11-27).

Each probe applies ONE controlled edit to every statement it matches and compares the model's
prediction before and after. Reported per probe and model:
  - flip_rate: share of edited statements whose predicted label changes;
  - mean_truth_shift: mean change in expected label index sum_i p_i * i, where the canonical
    order runs 0 = pants-fire ... 5 = true (positive = edit makes the model rate it truer).
Neither needs gold labels. A flip is diagnostic of sensitivity to the edited cue, not proof that
the original prediction relied on it (edits can change meaning). See docs/report/lexical_probes.md.

    python -m liar_shortcut_audit.probes --data-dir data/raw --split test --allow-test \
        --bundles artifacts/roberta_s42 artifacts/roberta_s43 artifacts/roberta_s44 \
        --out-dir artifacts/probes
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from liar_shortcut_audit.labels import LABELS

_PARTY = {"Democrat": "Republican", "Republican": "Democrat",
          "Democrats": "Republicans", "Republicans": "Democrats"}

# name -> (regex, replacement, rationale). Each changes one factor; patterns are case-sensitive.
PROBES: dict[str, tuple[str, Any, str]] = {
    "obama_to_bush": (r"\b(?:Barack )?Obama\b", "Bush",
                      "Swap a Democratic for a Republican president's name; claim text unchanged."),
    "obama_anonymized": (r"\b(?:President )?(?:Barack )?Obama\b", "the president",
                         "Remove the identity of the named person; keeps a person reference."),
    "party_swap": (r"\b(Democrats?|Republicans?)\b", lambda m: _PARTY[m.group(1)],
                   "Swap Democrat(s) <-> Republican(s) in both directions at once."),
    "muslim_to_christian": (r"\bMuslim(s?)\b", r"Christian\1",
                            "Swap a religious group the TF-IDF model associates with pants-fire."),
    "says_prefix_removed": (r"^Says ", "",
                            "Drop LIAR's editorial 'Says ...' framing; the claim is unchanged."),
    "percent_symbol": (r"\bpercent\b", "%",
                       "Meaning-preserving surface edit (control): 'percent' -> '%'."),
}


def apply_probe(texts: pd.Series, name: str) -> pd.Series:
    """Edited text for rows the probe changes; rows it does not change are dropped."""
    pattern, repl, _ = PROBES[name]
    edited = texts.map(lambda t: re.sub(pattern, repl, t))
    changed = edited != texts  # membership comes from the regex edit alone
    # Keep the original's sentence case ('Says the x' -> 'The x'); never adds a second change.
    edited = pd.Series([e[:1].upper() + e[1:] if o[:1].isupper() else e
                        for o, e in zip(texts, edited)], index=texts.index)
    return edited[changed]


def expected_truth(proba: np.ndarray) -> np.ndarray:
    return proba @ np.arange(len(LABELS))


def probe_summary(orig: np.ndarray, edit: np.ndarray) -> dict:
    flips = orig.argmax(1) != edit.argmax(1)
    return {"n": len(orig),
            "flip_rate": round(float(flips.mean()), 4) if len(orig) else None,
            "mean_truth_shift": round(float((expected_truth(edit) - expected_truth(orig)).mean()), 4)
            if len(orig) else None}


def run_probes(df: pd.DataFrame, models: dict, out_dir: Path) -> dict:
    """models: name -> (predict_proba(list[str]) -> (n, 6) array, seed)."""
    from liar_shortcut_audit.baselines import prediction_records, write_jsonl

    out_dir.mkdir(parents=True, exist_ok=True)
    pairs, rows = [], []
    for probe in PROBES:
        edited = apply_probe(df["statement"], probe)
        for idx, text in edited.items():
            pairs.append({"probe": probe, "example_id": f"{df.at[idx, 'example_id']}::{probe}",
                          "original": df.at[idx, "statement"], "edited": text})
            rows.append(idx)
    pairs_df = pd.DataFrame(pairs)
    write_jsonl(pairs, out_dir / "pairs.jsonl")

    summary = {"probes": {k: v[2] for k, v in PROBES.items()}, "results": {}}
    for model_name, (predict, seed) in models.items():
        base = df.loc[rows, ["label"]].reset_index(drop=True)
        base["example_id"] = pairs_df["example_id"]
        p_orig = predict(pairs_df["original"].tolist())
        p_edit = predict(pairs_df["edited"].tolist())
        for split, proba in (("probe-original", p_orig), ("probe-edited", p_edit)):
            write_jsonl(prediction_records(base.assign(split=split), proba, model_name, seed),
                        out_dir / model_name / f"{split}.jsonl")
        summary["results"][model_name] = {
            probe: probe_summary(p_orig[mask], p_edit[mask])
            for probe in PROBES for mask in [(pairs_df["probe"] == probe).to_numpy()]
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# Anushka's recorded selection (docs/EXPERIMENT_LOG.md, 3fac894). Re-running her grid search is
# not reproducible across environments: C=3 and C=10 are a near-tie on validation macro-F1.
TFIDF_SELECTED = {"C": 3.0, "class_weight": "balanced"}


def _tfidf_model(data_dir: Path):
    """Refit Anushka's selected tfidf_logreg on train with her committed baselines.py."""
    from liar_shortcut_audit.baselines import build_model, load_config
    from liar_shortcut_audit.data import load_liar_split

    cfg = load_config(Path("configs/baseline_default.yaml"))
    train = load_liar_split("train", data_dir)
    model = build_model("tfidf_logreg", cfg, **TFIDF_SELECTED).fit(train, train["label_id"])
    print(f"tfidf_logreg fitted with recorded selection {TFIDF_SELECTED}")
    return (lambda texts: model.predict_proba(pd.DataFrame({"statement": texts}))), cfg["seed"]


def main(argv=None) -> None:
    from liar_shortcut_audit.data import load_liar_split
    from liar_shortcut_audit.inference import ModelBundle

    parser = argparse.ArgumentParser(description="Run lexical probes.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--bundles", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--no-tfidf", action="store_true")
    parser.add_argument("--allow-test", action="store_true",
                        help="required for --split test; only after models are frozen")
    args = parser.parse_args(argv)
    if args.split == "test" and not args.allow_test:
        parser.error("Probing test needs --allow-test (models must be frozen first).")

    models = {}
    for path in args.bundles:
        bundle = ModelBundle.load(path)
        name = f"{bundle.metadata['model_name']}_s{bundle.metadata['seed']}"
        models[name] = (bundle.predict_proba, bundle.metadata["seed"])
    if not args.no_tfidf:
        models["tfidf_logreg"] = _tfidf_model(args.data_dir)
    summary = run_probes(load_liar_split(args.split, args.data_dir), models,
                         args.out_dir / args.split)
    print(json.dumps(summary["results"], indent=2))


if __name__ == "__main__":
    main()
