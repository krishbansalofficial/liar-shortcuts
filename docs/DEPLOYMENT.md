# Deployment and release

Owner: Omarfahdi. The service is a research prototype. It reproduces historical LIAR/PolitiFact labels and is **not** an independent fact-check.

## What is served
- `GET /health` and `POST /predict` from `src/liar_shortcut_audit/api.py`. The request/response contract is in [`INTERFACES.md`](INTERFACES.md#api).
- The model is Krish's text-only RoBERTa bundle (primary: seed 42, `artifacts/roberta_s42`), loaded through `serving.load_predictor`. Input is the statement text only.
- Model weights are never committed or baked into the image. They are mounted at run time.

## Configuration
| Variable | Default (Docker) | Meaning |
|---|---|---|
| `LIAR_MODEL_BUNDLE` | `/model` | Bundle directory to load. A bad path stops startup with the loader's error. |
| `LIAR_USE_MOCK` | unset | `1` serves `MockPredictor` (no weights). Overrides the bundle. |
| `LIAR_DEVICE` | auto | `cpu` or `cuda`. Default: CUDA if available. |
| `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` | `1` | The container never contacts the Hugging Face Hub. |

If neither a bundle nor the mock is set, the service starts, `/health` reports `"status": "no_model"`, and `/predict` returns 503.

## Run locally (no Docker)
```bash
python -m venv .venv && source .venv/bin/activate
make install-cpu
LIAR_MODEL_BUNDLE=artifacts/roberta_s42 make api   # real model
make api-mock                                      # no weights
```
Open <http://localhost:8000/docs> for the interactive OpenAPI page.

## Run with Docker
The image is CPU-only (`python:3.11-slim` + CPU torch, about 2.3 GB), runs as a non-root user, and has a `HEALTHCHECK` on `/health`.
```bash
make docker-build                                    # docker build -t liar-shortcut-audit:latest .
make docker-run BUNDLE=$PWD/artifacts/roberta_s42    # mounts the bundle read-only at /model
make docker-run-mock                                 # no weights
```
Equivalent raw command:
```bash
docker run --rm -p 8000:8000 -v "$PWD/artifacts/roberta_s42:/model:ro" liar-shortcut-audit:latest
```
The bundle directory must be readable by UID 10001 inside the container (`chmod -R a+rX <bundle>` if needed).

## Example request and response
```bash
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"statement": "Says the unemployment rate has doubled since last year."}'
```
Response shape (this example is from the mock predictor, so the numbers are not model output):
```json
{
  "predicted_label": "half-true",
  "probabilities": {"pants-fire": 0.1, "false": 0.1, "barely-true": 0.1,
                    "half-true": 0.5, "mostly-true": 0.1, "true": 0.1},
  "model_version": "mock@0",
  "disclaimer": "Predictions reproduce historical PolitiFact ratings from the LIAR dataset. They are not an independent fact-check of the statement."
}
```
With the real bundle, `model_version` is `<model_name>@<git_commit[:12]>` from `bundle.json`.

Errors: 422 for a missing, blank, non-string or over-2000-character `statement`, or any extra field such as `speaker`; 503 when no model is loaded.

## CI
`.github/workflows/ci.yml` runs on every push to `main` (and on manual dispatch):
1. **test**: Python 3.11, CPU-only torch, `ruff check src tests`, `pytest -q`. `HF_HUB_OFFLINE=1`, so no weights are downloaded; model tests use tiny locally built models and API tests use `MockPredictor`.
2. **docker** (after test): builds the image, runs it with `LIAR_USE_MOCK=1`, and checks `/health`, a valid `/predict`, and a 422 for a blank statement.

## Release checklist (v1.0, target 2026-12-01)
Tick each item with evidence (command output or commit) in `docs/TEAM_HANDOFF.md` before tagging.

- [ ] Every owner's status-board row is Done with a commit on `main`.
- [ ] CI is green on the commit to be tagged (test and docker jobs).
- [ ] Clean checkout: `git clone` -> `make install-cpu` -> `make lint` -> `make test` all pass.
- [ ] `make docker-build` succeeds from the clean checkout.
- [ ] Container serves the real bundle: `make docker-run BUNDLE=.../roberta_s42`; `/health` shows `roberta-base-text-only@<commit>`; `/predict` returns six probabilities summing to 1 and the disclaimer.
- [ ] The bundle's `bundle.json` has `git_dirty_src_or_configs: false`.
- [ ] No data, weights, secrets or `.env` in Git: `git ls-files | grep -E '\.(safetensors|bin|pt)$|^data/raw|^artifacts/|\.env$'` is empty.
- [ ] Final report (Ishaan), model card (Krish), data dictionary (Anushka) and this file are up to date.
- [ ] Tag: `git tag -a v1.0.0 -m "LIAR Shortcut Audit v1.0.0" && git push origin v1.0.0`, then bump `__version__` / `pyproject.toml` version to match (both are `0.1.0` until release).
- [ ] Record the tag, the commit and the checklist evidence in `docs/TEAM_HANDOFF.md`.

## Known limitations
- CPU inference only in the image. One statement per request; no batching, auth or rate limiting. This is a demo service, not a production deployment.
- The image does not contain a model. Get the bundle from the GitHub Release `model-roberta-s42` (download steps: Krish's 2026-11-29 entry in `docs/TEAM_HANDOFF.md`). Serving it was verified on 2026-11-30; re-check it on the release commit (see checklist).
