"""Predictor adapter: mock shape matches the real bundle predictor."""
import pytest
from test_inference import make_tiny_base

from liar_shortcut_audit.labels import LABELS
from liar_shortcut_audit.serving import MockPredictor, load_predictor
from liar_shortcut_audit.train_transformer import save_bundle


def _check_shape(out, n):
    assert len(out) == n
    for row in out:
        assert set(row) == {"predicted_label", "probabilities"}
        assert list(row["probabilities"]) == list(LABELS)
        assert sum(row["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
        assert row["predicted_label"] == max(row["probabilities"], key=row["probabilities"].get)


def test_mock_predictor_shape():
    mock = MockPredictor("false")
    _check_shape(mock.predict(["a", "b", "c"]), 3)
    assert mock.predict(["x"])[0]["predicted_label"] == "false"
    assert mock.predict([]) == []
    with pytest.raises(ValueError):
        MockPredictor("TRUE")


def test_real_and_mock_predictors_match_shape(tmp_path):
    model, tok = make_tiny_base(tmp_path / "base")
    save_bundle(model, tok, tmp_path / "bundle",
                {"model_name": "tiny", "text_column": "statement", "max_length": 16, "seed": 0})
    real = load_predictor(tmp_path / "bundle", device="cpu")
    _check_shape(real.predict(["the tax rate is up", "jobs"]), 2)
    assert isinstance(real.model_version, str) and isinstance(MockPredictor.model_version, str)
