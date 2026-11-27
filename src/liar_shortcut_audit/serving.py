"""Predictor adapter for the API. Owner: Krish (moved from Omarfahdi, 2026-11-27).

`api.py` depends only on the `Predictor` protocol below:
    predictor = load_predictor(os.environ["LIAR_MODEL_BUNDLE"])   # real model bundle
    predictor = MockPredictor()                                  # tests: no weights, no torch work
    predictor.predict(["statement"]) -> [{"predicted_label": str, "probabilities": {label: p}}]
    predictor.model_version -> str
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

from liar_shortcut_audit.labels import LABELS

DISCLAIMER = (
    "Predictions reproduce historical PolitiFact ratings from the LIAR dataset. "
    "They are not an independent fact-check of the statement."
)


class Predictor(Protocol):
    @property
    def model_version(self) -> str: ...

    def predict(self, texts: list[str]) -> list[dict]: ...


def load_predictor(bundle_dir: Path | str, device: str | None = None) -> Predictor:
    """Load a model bundle written by train_transformer.py (validates labels and version)."""
    from liar_shortcut_audit.inference import ModelBundle  # lazy: keeps torch out of mock paths

    return ModelBundle.load(bundle_dir, device=device)


class MockPredictor:
    """Deterministic stand-in with the real predictor's output shape. Never loads weights."""

    model_version = "mock@0"

    def __init__(self, label: str = "half-true"):
        if label not in LABELS:
            raise ValueError(f"Unknown label {label!r}")
        self.label = label

    def predict(self, texts: list[str]) -> list[dict]:
        rest = 0.5 / (len(LABELS) - 1)
        probs = {lab: (0.5 if lab == self.label else rest) for lab in LABELS}
        return [{"predicted_label": self.label, "probabilities": dict(probs)} for _ in texts]
