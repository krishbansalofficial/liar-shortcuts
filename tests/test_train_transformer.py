"""Training-loop smoke test on a tiny local model and synthetic data (no downloads)."""
import json

import pytest
from test_inference import fake_split, make_tiny_base

from liar_shortcut_audit import train_transformer as tt
from liar_shortcut_audit.inference import ModelBundle


def test_score_macro_f1_counts_missing_classes():
    # Perfect on two classes, but macro-F1 averages over all six labels.
    assert tt.score([0, 5], [0, 5]) == {"macro_f1": pytest.approx(2 / 6), "accuracy": 1.0}


def test_load_config_matches_labels():
    config = tt.load_config("configs/roberta_base.yaml")
    assert config["num_labels"] == 6 and config["text_column"] == "statement"


def test_train_smoke_never_reads_test(tmp_path, monkeypatch):
    requested = []

    def fake_loader(split, data_dir):
        requested.append(split)
        return fake_split(24 if split == "train" else 12, seed=len(requested))

    monkeypatch.setattr(tt, "load_liar_split", fake_loader)
    make_tiny_base(tmp_path / "base")
    config = {"model_name": str(tmp_path / "base"), "num_labels": 6, "max_length": 16,
              "learning_rate": 1e-3, "weight_decay": 0.0, "epochs": 2, "train_batch_size": 8,
              "eval_batch_size": 8, "seed": 3, "text_column": "statement",
              "label_column": "label", "run_name": "tiny-smoke"}

    summary = tt.train(config, tmp_path, tmp_path / "out")

    assert requested == ["train", "validation"]
    assert len(summary["history"]) == 2
    best_f1 = max(h["val_macro_f1"] for h in summary["history"])
    assert summary["best"]["val_macro_f1"] == best_f1
    meta = json.loads((tmp_path / "out" / "bundle.json").read_text())
    assert meta["selected_checkpoint"] == summary["best"] and meta["seed"] == 3
    preds = ModelBundle.load(tmp_path / "out", "cpu").predict(["the tax rate is up"])
    assert preds[0]["predicted_label"] in meta["labels"]
