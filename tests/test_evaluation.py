"""Evaluation tests on small synthetic prediction files; no LIAR files or network needed."""

import json

import numpy as np
import pytest

from liar_shortcut_audit import evaluation
from liar_shortcut_audit.baselines import compute_metrics as baseline_metrics
from liar_shortcut_audit.labels import LABELS


def record(i, gold, pred, seed=42, model="m", split="test"):
    proba = [0.02] * 6
    proba[LABELS.index(pred)] = 0.9
    return {"example_id": str(i), "gold_label": gold, "predicted_label": pred,
            "probabilities": proba, "model_name": model, "split": split, "seed": seed}


def records(preds, **kwargs):
    return [record(i, LABELS[i], p, **kwargs) for i, p in enumerate(preds)]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_metrics_hand_computed():
    # Class 0 predicted twice (one right); class 1 never predicted; the rest right.
    m = evaluation.compute_metrics([0, 1, 2, 3, 4, 5], [0, 0, 2, 3, 4, 5])
    assert m["accuracy"] == pytest.approx(5 / 6)
    assert m["per_class"]["pants-fire"]["precision"] == pytest.approx(0.5)
    assert m["per_class"]["false"]["f1"] == 0.0
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0 + 4) / 6)
    assert m["macro_recall"] == pytest.approx(5 / 6)
    assert m["confusion_matrix"]["rows_gold_cols_pred"][1][0] == 1


def test_metrics_agree_with_baseline_module():
    rng = np.random.default_rng(0)
    gold, pred = rng.integers(0, 6, 200), rng.integers(0, 6, 200)
    ours, theirs = evaluation.compute_metrics(gold, pred), baseline_metrics(gold, pred)
    for key in ("accuracy", "macro_f1", "macro_precision", "macro_recall"):
        assert ours[key] == pytest.approx(theirs[key])


def test_metrics_reject_bad_input():
    with pytest.raises(ValueError):
        evaluation.compute_metrics([], [])
    with pytest.raises(ValueError):
        evaluation.compute_metrics([0, 1], [0])
    with pytest.raises(ValueError):
        evaluation.compute_metrics([0], [6])


@pytest.mark.parametrize("change", [
    {"gold_label": "mostly-false"},
    {"probabilities": [1.0, 0.0]},
    {"probabilities": [0.5] * 6},
    {"predicted_label": "true"},
])
def test_validation_rejects_bad_records(change):
    rows = records(LABELS)
    rows[0] = rows[0] | change
    with pytest.raises(evaluation.PredictionError):
        evaluation.validate_records(rows)


def test_validation_rejects_duplicates_and_mixed_seeds():
    rows = records(LABELS)
    with pytest.raises(evaluation.PredictionError, match="duplicate"):
        evaluation.validate_records(rows + rows[:1])
    rows[0]["seed"] = 7
    with pytest.raises(evaluation.PredictionError, match="mixed seed"):
        evaluation.validate_records(rows)


def test_gold_check():
    rows = records(LABELS)
    gold = {str(i): label for i, label in enumerate(LABELS)}
    evaluation.check_against_gold(rows, gold, "x")
    with pytest.raises(evaluation.PredictionError, match="ID mismatch"):
        evaluation.check_against_gold(rows[1:], gold, "x")
    with pytest.raises(evaluation.PredictionError, match="gold labels differ"):
        evaluation.check_against_gold(rows, gold | {"0": "true"}, "x")


def test_aggregate_seeds_uses_sample_std():
    all_right = evaluation.evaluate_records(records(LABELS, seed=1))
    all_one = evaluation.evaluate_records(records(["true"] * 6, seed=2))
    row, = evaluation.aggregate_seeds([all_right, all_one])
    values = [all_right["macro_f1"], all_one["macro_f1"]]
    assert row["macro_f1"] == pytest.approx(np.mean(values))
    assert row["macro_f1_std"] == pytest.approx(np.std(values, ddof=1))
    with pytest.raises(evaluation.PredictionError, match="same seed"):
        evaluation.aggregate_seeds([all_right, all_right])


def test_find_and_evaluate_files_skips_other_files(tmp_path):
    write(tmp_path / "a" / "test.jsonl", records(LABELS))
    write(tmp_path / "a" / "probe.jsonl", records(LABELS, split="probe-edited"))
    write(tmp_path / "a" / "pairs.jsonl", [{"original": "x", "edited": "y"}])
    files = evaluation.find_prediction_files([tmp_path])
    assert [f.name for f in files] == ["probe.jsonl", "test.jsonl"]
    result, = evaluation.evaluate_files(files)
    assert result["split"] == "test" and result["macro_f1"] == 1.0
    assert "| m |" in evaluation.summary_markdown(evaluation.aggregate_seeds([result]))
