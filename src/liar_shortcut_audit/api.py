"""FastAPI inference service. Owner: Omarfahdi.

Endpoints:
    GET  /health   -> service status and the loaded model version
    POST /predict  -> {"statement": str} -> six-class label, probabilities, model version, disclaimer

The predictor comes from Krish's `serving.py` adapter. At startup it is chosen by environment:
    LIAR_USE_MOCK=1             -> MockPredictor (no weights; demos and CI smoke tests)
    LIAR_MODEL_BUNDLE=<dir>     -> load_predictor(<dir>) (a bundle from train_transformer.py)
    neither                     -> service starts, /health reports no model, /predict returns 503
A bundle path that fails to load stops startup with the loader's error (fail fast).

Tests build the app with `create_app(predictor=MockPredictor())`, so they never load weights.
"""
from __future__ import annotations

import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from liar_shortcut_audit import __version__
from liar_shortcut_audit.labels import LABELS
from liar_shortcut_audit.serving import DISCLAIMER, MockPredictor, Predictor, load_predictor

BUNDLE_ENV = "LIAR_MODEL_BUNDLE"
MOCK_ENV = "LIAR_USE_MOCK"
DEVICE_ENV = "LIAR_DEVICE"
# LIAR statements are short (the tokenizer truncates at 128 tokens); this only bounds request size.
MAX_STATEMENT_CHARS = 2000


class PredictRequest(BaseModel):
    """Statement text only. Speaker or other metadata fields are rejected, not silently ignored."""

    model_config = ConfigDict(extra="forbid")

    statement: str = Field(
        ...,
        min_length=1,
        max_length=MAX_STATEMENT_CHARS,
        examples=["Says the unemployment rate has doubled since last year."],
    )

    @field_validator("statement")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("statement must contain non-whitespace text")
        return value


class PredictResponse(BaseModel):
    predicted_label: str
    probabilities: dict[str, float] = Field(description="All six labels, canonical order.")
    model_version: str
    disclaimer: str


class HealthResponse(BaseModel):
    status: str = Field(description='"ok" when a model is loaded, otherwise "no_model".')
    model_loaded: bool
    model_version: str | None
    api_version: str
    labels: list[str]


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def predictor_from_env(env: Mapping[str, str] | None = None) -> Predictor | None:
    """Resolve the predictor from environment variables (see module docstring)."""
    env = os.environ if env is None else env
    if _truthy(env.get(MOCK_ENV)):
        return MockPredictor()
    bundle = (env.get(BUNDLE_ENV) or "").strip()
    if bundle:
        return load_predictor(bundle, device=(env.get(DEVICE_ENV) or None))
    return None


def create_app(predictor: Predictor | None = None) -> FastAPI:
    """Build the app. Pass `predictor` to inject one (tests); otherwise it is read from env."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.predictor = predictor if predictor is not None else predictor_from_env()
        yield

    app = FastAPI(
        title="LIAR Shortcut Audit classifier",
        version=__version__,
        description="Six-class LIAR statement classifier (research prototype). " + DISCLAIMER,
        lifespan=lifespan,
    )

    def _predictor(request: Request) -> Predictor | None:
        return getattr(request.app.state, "predictor", None)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        p = _predictor(request)
        return HealthResponse(
            status="ok" if p is not None else "no_model",
            model_loaded=p is not None,
            model_version=p.model_version if p is not None else None,
            api_version=__version__,
            labels=list(LABELS),
        )

    # Sync handler: FastAPI runs it in a worker thread, so CPU-bound inference
    # does not block the event loop.
    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        p = _predictor(request)
        if p is None:
            raise HTTPException(
                status_code=503,
                detail=f"No model loaded. Set {BUNDLE_ENV} to a model bundle directory.",
            )
        result = p.predict([body.statement])[0]
        return PredictResponse(
            predicted_label=result["predicted_label"],
            probabilities={label: float(result["probabilities"][label]) for label in LABELS},
            model_version=p.model_version,
            disclaimer=DISCLAIMER,
        )

    return app


app = create_app()
