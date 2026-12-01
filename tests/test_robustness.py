"""Robustness tests with synthetic data and a stub NER; no spaCy, weights or network needed."""

import csv
import json
import re
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from liar_shortcut_audit import baselines, robustness
from liar_shortcut_audit.data import ADJUSTED_CREDIT_COLUMNS, CREDIT_COLUMNS
from liar_shortcut_audit.evaluation import load_predictions
from liar_shortcut_audit.labels import LABELS


class StubNLP:
    """Tags 'Ohio' as GPE, 'Obama' as PERSON and '2010' as DATE (which must stay)."""

    TAGS: ClassVar = {"Ohio": "GPE", "Obama": "PERSON", "2010": "DATE"}

    def pipe(self, texts):
        for text in texts:
            ents = [
                SimpleNamespace(start_char=m.start(), end_char=m.end(), label_=self.TAGS[m[0]])
                for m in re.finditer("|".join(self.TAGS), text)
            ]
            yield SimpleNamespace(ents=ents)


def make_pool(n_speakers=60, per_speaker=6):
    rows = []
    for s in range(n_speakers):
        for i in range(per_speaker):
            label_id = (s + i) % 6
            rows.append({
                "example_id": str(len(rows)), "split": "train", "label": LABELS[label_id],
                "label_id": label_id, "statement": f"Obama cut budget {label_id} in Ohio",
                "subject": "economy", "speaker": f"speaker {s}", "job": "", "state": "Ohio",
                "party": "none", "context": "a speech",
                **{c: 0 for c in CREDIT_COLUMNS}, **{c: 0 for c in ADJUSTED_CREDIT_COLUMNS},
                "credit_adjust_clipped": False,
            })
    return pd.DataFrame(rows)


def test_mask_text_replaces_spans():
    assert robustness.mask_text("Obama in Ohio", [(0, 5, "PERSON"), (9, 13, "GPE")]) == (
        "[PERSON] in [GPE]"
    )
    with pytest.raises(ValueError):
        robustness.mask_text("Obama", [(0, 4, "PERSON"), (2, 5, "PERSON")])


def test_mask_entities_keeps_numbers_and_dates():
    out = robustness.mask_entities(["Obama visited Ohio in 2010", "Taxes rose"], StubNLP())
    assert out["masked"].tolist() == ["[PERSON] visited [GPE] in 2010", "Taxes rose"]
    assert out["changed"].tolist() == [True, False]
    assert out["entities"][0] == [["Obama", "PERSON"], ["Ohio", "GPE"]]


def test_run_masking_reports_deltas_and_artifacts(tmp_path):
    df = make_pool(2, 6).assign(split="test")

    def predict(texts):  # right on unmasked text, always "pants-fire" once masked
        proba = np.full((len(texts), 6), 0.02)
        for i, text in enumerate(texts):
            proba[i, 0 if "[" in text else int(re.search(r"budget (\d)", text)[1])] = 0.9
        return proba

    summary = robustness.run_masking(df, {"stub_s7": (predict, 7)}, StubNLP(), tmp_path)
    result = summary["results"]["stub_s7"]
    assert summary["n_changed"] == len(df)
    assert result["all"]["original_macro_f1"] == 1.0
    assert result["all"]["delta_accuracy"] == pytest.approx(5 / 6)
    assert result["all"]["flip_rate"] == pytest.approx(5 / 6)
    assert load_predictions(tmp_path / "stub_s7" / "masked.jsonl")[0]["split"] == "test-masked"
    errors = json.loads((tmp_path / "stub_s7" / "errors.json").read_text(encoding="utf-8"))
    assert errors and all(e["gold"] != e["prediction_after_masking"] for e in errors)
    with open(tmp_path / "audit_sample.csv", encoding="utf-8", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == len(df)


@pytest.mark.parametrize("fold", [0, 9])
def test_speaker_disjoint_split_has_no_shared_speaker(fold):
    pool = make_pool()
    splits = robustness.make_split(pool, "speaker-disjoint", 42, fold)
    robustness.check_disjoint(splits)
    ids = [i for d in splits.values() for i in d["example_id"]]
    assert sorted(ids) == sorted(pool["example_id"])
    assert robustness.describe_split(splits)["test"]["rows_with_speaker_in_train"] == 0


@pytest.mark.parametrize("scheme", robustness.SCHEMES)
def test_folds_test_every_row_once(scheme):
    pool = make_pool()
    rows = np.concatenate(robustness.make_folds(pool, scheme, 3))
    assert sorted(rows.tolist()) == list(range(len(pool)))


def test_splits_are_deterministic_and_control_shares_speakers():
    pool = make_pool()
    a = robustness.make_split(pool, "pooled-random", 3, 2)
    b = robustness.make_split(pool, "pooled-random", 3, 2)
    assert a["test"]["example_id"].tolist() == b["test"]["example_id"].tolist()
    with pytest.raises(ValueError, match="Speakers in both"):
        robustness.check_disjoint(a)
    with pytest.raises(ValueError):
        robustness.make_split(pool, "other", 3, 0)
    with pytest.raises(ValueError):
        robustness.make_split(pool, "pooled-random", 3, 10)


def test_missing_speakers_get_their_own_groups():
    pool = make_pool(2, 2)
    pool["speaker"] = ["", "", " Jane  Doe", "jane doe"]
    groups = robustness.speaker_groups(pool)
    assert groups[0] != groups[1]
    assert groups[2] == groups[3] == "jane doe"


def test_speaker_stress_pools_folds(tmp_path):
    cfg = baselines.load_config(None)
    cfg["grid"] = {"C": [1.0], "class_weight": [None]}
    cfg["tfidf"]["min_df"] = 1
    pool = make_pool()
    summary = robustness.run_speaker_stress(pool, cfg, tmp_path, seed=1)
    assert len(summary["runs"]) == 2 * 10 * 3
    assert len(summary["aggregated"]) == 2 * 3
    assert all(row["pooled"]["n"] == len(pool) for row in summary["aggregated"])
    records = load_predictions(
        tmp_path / "speaker-disjoint" / "tfidf_logreg" / "fold0.jsonl"
    )
    assert records[0]["split"] == "speaker-disjoint-test"


def test_seen_unseen(tmp_path):
    pool = make_pool(4, 6)
    train = pool[pool["speaker"] == "speaker 0"]
    test = pool[pool["speaker"].isin(["speaker 0", "speaker 1"])].assign(split="test")
    proba = np.eye(6)[test["label_id"].to_numpy()]
    path = tmp_path / "preds.jsonl"
    baselines.write_jsonl(baselines.prediction_records(test, proba, "m", 1), path)
    summary = robustness.seen_unseen(test, train, [path], tmp_path / "out")
    assert summary["subsets"]["seen"]["n"] == 6 and summary["subsets"]["unseen"]["n"] == 6
    assert summary["results"][0]["unseen"]["macro_f1"] == 1.0


def test_roberta_on_custom_split_restores_loader(tmp_path):
    pytest.importorskip("torch")
    from test_inference import make_tiny_base

    from liar_shortcut_audit import train_transformer

    make_tiny_base(tmp_path / "base")
    config = {"model_name": str(tmp_path / "base"), "num_labels": 6, "max_length": 16,
              "learning_rate": 1e-3, "weight_decay": 0.0, "epochs": 1, "train_batch_size": 16,
              "eval_batch_size": 16, "seed": 3, "text_column": "statement",
              "label_column": "label", "run_name": "tiny"}
    loader = train_transformer.load_liar_split
    result = robustness.train_roberta_on_split(
        make_pool(), "speaker-disjoint", 1, 0, config, tmp_path, tmp_path / "out"
    )
    assert train_transformer.load_liar_split is loader
    assert result["n"] == result["split"]["test"]["rows"]
    assert result["split"]["test"]["rows_with_speaker_in_train"] == 0
