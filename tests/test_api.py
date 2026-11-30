"""FastAPI service tests. They use MockPredictor or a tiny local bundle; no weight downloads."""
import pytest
from fastapi.testclient import TestClient
from test_inference import make_tiny_base

from liar_shortcut_audit import __version__
from liar_shortcut_audit.api import (
    BUNDLE_ENV,
    MAX_STATEMENT_CHARS,
    MOCK_ENV,
    create_app,
    predictor_from_env,
)
from liar_shortcut_audit.labels import LABELS
from liar_shortcut_audit.serving import DISCLAIMER, MockPredictor
from liar_shortcut_audit.train_transformer import save_bundle


@pytest.fixture
def client():
    with TestClient(create_app(predictor=MockPredictor("false"))) as c:
        yield c


@pytest.fixture
def no_model_env(monkeypatch):
    monkeypatch.delenv(BUNDLE_ENV, raising=False)
    monkeypatch.delenv(MOCK_ENV, raising=False)


def test_health_reports_loaded_model(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_version": MockPredictor.model_version,
        "api_version": __version__,
        "labels": list(LABELS),
    }


def test_predict_returns_label_probabilities_and_disclaimer(client):
    r = client.post("/predict", json={"statement": "  The tax rate is up.  "})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"predicted_label", "probabilities", "model_version", "disclaimer"}
    assert body["predicted_label"] == "false"
    assert list(body["probabilities"]) == list(LABELS)
    assert sum(body["probabilities"].values()) == pytest.approx(1.0)
    assert body["predicted_label"] == max(body["probabilities"], key=body["probabilities"].get)
    assert body["model_version"] == MockPredictor.model_version
    assert body["disclaimer"] == DISCLAIMER


def test_predict_strips_whitespace_before_inference():
    seen = []

    class Recorder(MockPredictor):
        def predict(self, texts):
            seen.extend(texts)
            return super().predict(texts)

    with TestClient(create_app(predictor=Recorder())) as c:
        assert c.post("/predict", json={"statement": "\n jobs are up \t"}).status_code == 200
    assert seen == ["jobs are up"]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"statement": ""},
        {"statement": "   \n\t"},
        {"statement": None},
        {"statement": 123},
        {"statement": "x" * (MAX_STATEMENT_CHARS + 1)},
        {"statement": "Jobs are up.", "speaker": "barack-obama"},
        ["Jobs are up."],
    ],
    ids=["missing", "empty", "blank", "null", "number", "too-long", "extra-metadata", "list"],
)
def test_predict_rejects_invalid_requests(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_accepts_max_length_statement(client):
    r = client.post("/predict", json={"statement": "x" * MAX_STATEMENT_CHARS})
    assert r.status_code == 200


def test_no_model_configured_gives_503(no_model_env):
    with TestClient(create_app()) as c:
        health = c.get("/health").json()
        assert health["status"] == "no_model"
        assert health["model_loaded"] is False
        assert health["model_version"] is None
        r = c.post("/predict", json={"statement": "Jobs are up."})
    assert r.status_code == 503
    assert BUNDLE_ENV in r.json()["detail"]


def test_mock_env_selects_mock_predictor(no_model_env, monkeypatch):
    monkeypatch.setenv(MOCK_ENV, "1")
    with TestClient(create_app()) as c:
        assert c.get("/health").json()["model_version"] == MockPredictor.model_version
        assert c.post("/predict", json={"statement": "Jobs are up."}).status_code == 200


def test_predictor_from_env_precedence_and_defaults():
    assert predictor_from_env({}) is None
    assert predictor_from_env({MOCK_ENV: "0", BUNDLE_ENV: "  "}) is None
    assert isinstance(predictor_from_env({MOCK_ENV: "true", BUNDLE_ENV: "/nope"}), MockPredictor)


def test_bundle_env_loads_real_bundle(no_model_env, monkeypatch, tmp_path):
    model, tok = make_tiny_base(tmp_path / "base")
    save_bundle(model, tok, tmp_path / "bundle",
                {"model_name": "tiny-api", "text_column": "statement", "max_length": 16,
                 "seed": 0, "git_commit": "abc123def456"})
    monkeypatch.setenv(BUNDLE_ENV, str(tmp_path / "bundle"))
    monkeypatch.setenv("LIAR_DEVICE", "cpu")
    with TestClient(create_app()) as c:
        version = c.get("/health").json()["model_version"]
        body = c.post("/predict", json={"statement": "the tax rate is up"}).json()
    assert version.startswith("tiny-api@")
    assert list(body["probabilities"]) == list(LABELS)
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert body["model_version"] == version


def test_bad_bundle_path_fails_startup(no_model_env, monkeypatch, tmp_path):
    monkeypatch.setenv(BUNDLE_ENV, str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError), TestClient(create_app()):
        pass
