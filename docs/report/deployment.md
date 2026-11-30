# Deployment: inference service, packaging and CI

Owner: Omarfahdi. Status: implemented and verified locally (2026-11-29). Operating instructions are in [`../DEPLOYMENT.md`](../DEPLOYMENT.md).

## What was built
- **API** (`api.py`): FastAPI `GET /health` and `POST /predict`. The predictor comes only from Krish's `serving.py` (`load_predictor`, `MockPredictor`, `DISCLAIMER`), so the service has no model code of its own. Every response carries the disclaimer that outputs reproduce historical PolitiFact labels.
- **Input design**: the request accepts only `statement`. Extra fields such as `speaker` are rejected (422) rather than ignored, so a client cannot believe metadata is being used by a text-only model. Blank and over-long (>2000 characters) statements are rejected.
- **Failure behaviour**: a misconfigured bundle path fails at startup instead of on the first request; no configured model gives an explicit 503 and `/health` says `no_model`.
- **Docker**: CPU-only `python:3.11-slim` image, non-root user, health check, Hugging Face Hub access disabled. Weights are mounted at `/model` at run time, never baked in.
- **CI**: lint + full test suite on CPU torch with the Hub disabled, then a Docker build and a container smoke test using the mock predictor.

## Verification (2026-11-29, macOS arm64, Python 3.12 venv, torch 2.15.0, transformers 5.24.1, fastapi 0.165.0)
- `pytest -q`: 74 passed (17 of them in `tests/test_api.py`). `ruff check src tests`: clean.
- `docker build`: succeeded; image about 2.3 GB.
- Container smoke tests:
  - `LIAR_USE_MOCK=1`: `/health` ok (`mock@0`); `/predict` 200 with six probabilities and the disclaimer; blank statement 422.
  - Tiny locally built bundle mounted at `/model`: `/health` ok (`tiny-docker@deadbeefcafe`); `/predict` 200. This exercises the real `load_predictor` path in the container. The tiny model has random weights, so its predictions are meaningless.
  - No bundle configured: `/health` `no_model`; `/predict` 503.
  - Default `/model` with nothing mounted: startup fails with "Application startup failed".
- Real model (2026-11-30): `roberta_s42` from the GitHub Release `model-roberta-s42` (zip sha256 matches Krish's entry) mounted at `/model`. `/health` ok, `roberta-base-text-only@d9114514416f`; Docker health check `healthy`; `/predict` 200 on three sample statements with probabilities summing to 1 and the disclaimer; blank statement 422. Ready in about 4 s on CPU.
- GitHub Actions run 46328750882 on 00444e3: `test` and `docker` jobs passed.

## Limitations
CPU-only image, one statement per request, no authentication or rate limiting. It is a demonstration service for a research prototype.
