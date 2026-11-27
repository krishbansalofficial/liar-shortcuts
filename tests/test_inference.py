"""Bundle round-trip and prediction export, using a tiny local model (no downloads)."""
import json

import numpy as np
import pandas as pd
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, RobertaConfig, RobertaForSequenceClassification

from liar_shortcut_audit import inference
from liar_shortcut_audit.inference import ModelBundle, export_predictions
from liar_shortcut_audit.labels import ID_TO_LABEL, LABEL_TO_ID, LABELS
from liar_shortcut_audit.train_transformer import save_bundle

WORDS = ["the", "tax", "rate", "is", "up", "down", "jobs", "crime", "never", "always", "obama", "said", "we", "have", "more", "less"]


def make_tiny_base(path):
    """Save a tiny random RoBERTa + word-level tokenizer to `path`; return (model, tok)."""
    vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "<s>", "</s>", *WORDS])}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", unk_token="<unk>",
                                  bos_token="<s>", eos_token="</s>")
    config = RobertaConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                           num_attention_heads=2, intermediate_size=32, pad_token_id=0,
                           max_position_embeddings=64, num_labels=len(LABELS),
                           id2label=ID_TO_LABEL, label2id=LABEL_TO_ID)
    model = RobertaForSequenceClassification(config)
    model.save_pretrained(path)
    tok.save_pretrained(path)
    return model, tok


def fake_split(n=24, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "example_id": [f"{i}" for i in range(n)],
        "statement": [" ".join(rng.choice(WORDS, 6)) for _ in range(n)],
        "label": [LABELS[i % len(LABELS)] for i in range(n)],
    })


@pytest.fixture
def bundle_dir(tmp_path):
    model, tok = make_tiny_base(tmp_path / "base")
    save_bundle(model, tok, tmp_path / "bundle",
                {"model_name": "tiny-test", "text_column": "statement", "max_length": 16,
                 "seed": 7, "git_commit": "abc123"})
    return tmp_path / "bundle"


def test_predict_returns_canonical_probabilities(bundle_dir):
    bundle = ModelBundle.load(bundle_dir, device="cpu")
    out = bundle.predict(["the tax rate is up", "crime never"])
    assert len(out) == 2
    for row in out:
        assert list(row["probabilities"]) == list(LABELS)
        assert sum(row["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
        assert row["predicted_label"] == max(row["probabilities"], key=row["probabilities"].get)
    assert bundle.model_version == "tiny-test@abc123"


def test_export_predictions_schema(bundle_dir, tmp_path):
    df = fake_split(10)
    out = tmp_path / "preds.jsonl"
    n = export_predictions(ModelBundle.load(bundle_dir, "cpu"), df, "validation", out)
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert n == len(records) == 10
    assert set(records[0]) == {"example_id", "gold_label", "predicted_label", "probabilities",
                               "model_name", "split", "seed"}
    assert records[0]["example_id"] == "0"
    assert records[0]["gold_label"] == df.label[0]
    assert len(records[0]["probabilities"]) == 6
    assert (records[0]["split"], records[0]["seed"]) == ("validation", 7)


def test_load_rejects_label_mismatch(bundle_dir):
    meta_path = bundle_dir / "bundle.json"
    meta = json.loads(meta_path.read_text())
    meta["labels"] = list(reversed(meta["labels"]))
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="canonical"):
        ModelBundle.load(bundle_dir, "cpu")


def test_load_rejects_model_head_mismatch(bundle_dir):
    config_path = bundle_dir / "config.json"
    config = json.loads(config_path.read_text())
    config["id2label"] = {str(i): lab for i, lab in enumerate(reversed(LABELS))}
    config["label2id"] = {lab: i for i, lab in enumerate(reversed(LABELS))}
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="head labels"):
        ModelBundle.load(bundle_dir, "cpu")


def test_cli_refuses_test_split_without_flag(tmp_path):
    with pytest.raises(SystemExit):
        inference.main(["--bundle", str(tmp_path), "--data-dir", str(tmp_path),
                        "--split", "test", "--out", str(tmp_path / "x.jsonl")])
