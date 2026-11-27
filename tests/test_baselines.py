"""Baseline tests on small synthetic data; no LIAR files or network needed."""

import json

import numpy as np
import pandas as pd
import pytest

from liar_shortcut_audit import baselines
from liar_shortcut_audit.data import ADJUSTED_CREDIT_COLUMNS, CREDIT_COLUMNS
from liar_shortcut_audit.labels import LABELS

CUES = {
    "pants-fire": "aliens hoax", "false": "never zero", "barely-true": "almost doubled",
    "half-true": "partly rose", "mostly-true": "largely grew", "true": "exactly reported",
}


def make_split(split: str, n_per_label: int, offset: int) -> pd.DataFrame:
    rows = []
    for i in range(n_per_label):
        for label_id, label in enumerate(LABELS):
            rows.append({
                "example_id": str(offset + len(rows)),
                "split": split,
                "label": label,
                "label_id": label_id,
                "statement": f"The budget {CUES[label]} in year {i % 3}.",
                "subject": "economy,taxes" if i % 2 else "health-care",
                "speaker": f"speaker-{label_id}",
                "job": "" if i % 3 == 0 else "Senator",
                "state": "Ohio",
                "party": "democrat" if label_id % 2 else "republican",
                "context": "a speech" if i % 2 else "",
                **{c: label_id for c in CREDIT_COLUMNS},
                **{c: label_id for c in ADJUSTED_CREDIT_COLUMNS},
                "credit_adjust_clipped": False,
            })
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def splits():
    return {
        "train": make_split("train", 8, 0),
        "validation": make_split("validation", 3, 1000),
        "test": make_split("test", 3, 2000),
    }


@pytest.fixture
def cfg(tmp_path):
    cfg = baselines.load_config(None)
    cfg["grid"] = {"C": [1.0], "class_weight": [None]}
    cfg["tfidf"]["min_df"] = 1
    cfg["output_dir"] = str(tmp_path)
    return cfg


def test_model_fields_never_mix_text_and_metadata():
    assert baselines.MODEL_FIELDS["tfidf_logreg"] == ("statement",)
    assert baselines.MODEL_FIELDS["tfidf_linearsvc"] == ("statement",)
    meta = set(baselines.MODEL_FIELDS["metadata_logreg"])
    assert "statement" not in meta
    assert not meta & set(CREDIT_COLUMNS + ADJUSTED_CREDIT_COLUMNS)
    assert "statement" not in baselines.MODEL_FIELDS["metadata_credit_logreg"]
    assert baselines.LEAKAGE_DIAGNOSTIC_MODELS == {"metadata_credit_logreg"}


@pytest.mark.parametrize("name", baselines.MODEL_NAMES)
def test_every_baseline_fits_and_writes_artifacts(name, splits, cfg, tmp_path):
    summary = baselines.run_baseline(name, splits, cfg, tmp_path)
    assert summary["model_name"] == name
    for split in ("validation", "test"):
        path = tmp_path / name / "seed42" / f"predictions_{split}.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert len(records) == len(splits[split])
        first = records[0]
        assert set(first) == {"example_id", "gold_label", "predicted_label", "probabilities",
                              "model_name", "split", "seed"}
        assert first["split"] == split and first["seed"] == 42 and first["model_name"] == name
        for rec in records:
            assert len(rec["probabilities"]) == 6
            assert abs(sum(rec["probabilities"]) - 1) < 1e-4
            assert rec["predicted_label"] == LABELS[int(np.argmax(rec["probabilities"]))]
            assert rec["gold_label"] in LABELS
    assert (tmp_path / name / "seed42" / "metrics.json").is_file()


def test_text_model_ignores_metadata(splits, cfg):
    model = baselines.build_model("tfidf_logreg", cfg).fit(splits["train"],
                                                           splits["train"]["label_id"])
    shuffled = splits["test"].copy()
    for col in ("speaker", "party", "subject", "context", *ADJUSTED_CREDIT_COLUMNS):
        shuffled[col] = shuffled[col].sample(frac=1, random_state=0).to_numpy()
    np.testing.assert_allclose(model.predict_proba(splits["test"]), model.predict_proba(shuffled))


def test_metadata_model_ignores_statement(splits, cfg):
    model = baselines.build_model("metadata_logreg", cfg).fit(splits["train"],
                                                              splits["train"]["label_id"])
    changed = splits["test"].copy()
    changed["statement"] = "completely different words"
    np.testing.assert_allclose(model.predict_proba(splits["test"]), model.predict_proba(changed))


def test_metadata_handles_unseen_categories(splits, cfg):
    model = baselines.build_model("metadata_logreg", cfg).fit(splits["train"],
                                                              splits["train"]["label_id"])
    unseen = splits["test"].head(2).copy()
    unseen["speaker"] = "never-seen-before"
    unseen["subject"] = "new-topic"
    assert model.predict_proba(unseen).shape == (2, 6)


def test_selection_picks_best_validation_score(splits, cfg):
    # select_and_fit only receives train and validation, so test cannot influence selection.
    cfg["grid"] = {"C": [0.001, 10.0], "class_weight": [None, "balanced"]}
    _, params, history = baselines.select_and_fit("tfidf_logreg", splits["train"],
                                                  splits["validation"], cfg)
    assert len(history) == 4
    best = max(history, key=lambda h: h["validation_macro_f1"])
    first_best = next(h for h in history if h["validation_macro_f1"] == best["validation_macro_f1"])
    assert params == {k: first_best[k] for k in ("C", "class_weight")}


def test_learns_obvious_text_signal(splits, cfg):
    model, _, _ = baselines.select_and_fit("tfidf_logreg", splits["train"],
                                           splits["validation"], cfg)
    metrics = baselines.compute_metrics(splits["test"]["label_id"], model.predict(splits["test"]))
    assert metrics["macro_f1"] > 0.9


def test_deterministic_predictions(splits, cfg):
    def proba():
        m = baselines.build_model("tfidf_linearsvc", cfg).fit(splits["train"],
                                                              splits["train"]["label_id"])
        return m.predict_proba(splits["test"])
    np.testing.assert_array_equal(proba(), proba())


def test_compute_metrics_known_values():
    m = baselines.compute_metrics([0, 1, 2, 2], [0, 1, 2, 1])
    assert m["accuracy"] == 0.75
    assert m["confusion_matrix"]["rows_gold_cols_pred"][2][1] == 1
    assert m["per_class"]["pants-fire"]["f1"] == 1.0


def test_unknown_model_and_config_rejected(cfg):
    with pytest.raises(ValueError):
        baselines.build_model("bert", cfg)
    bad = baselines.load_config(None)
    assert set(bad["models"]) == set(baselines.MODEL_NAMES)
