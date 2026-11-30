# LIAR Shortcut Audit

A reproducible shortcut-learning and robustness audit for LIAR statement classification. This project predicts historical PolitiFact labels; it does not independently verify claims.

## Quick start

Requires Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
make install-cpu      # CPU-only torch + project + dev tools (use `make install` for a CUDA torch)
make lint && make test
```

Data, training and evaluation commands are documented by each workstream:

- Data and classical baselines: [`data/README.md`](data/README.md), [`docs/report/data_baselines.md`](docs/report/data_baselines.md)
- RoBERTa training and inference: [`docs/report/training.md`](docs/report/training.md), [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)
- Lexical probes: [`docs/report/lexical_probes.md`](docs/report/lexical_probes.md)
- Interfaces (labels, loader, predictions, model bundle, API): [`docs/INTERFACES.md`](docs/INTERFACES.md)

## Inference API

A small FastAPI service serves the text-only RoBERTa model. Full instructions, including Docker and the release checklist, are in [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

```bash
# Local, with a trained bundle (weights are never committed; see docs/INTERFACES.md "Model bundle")
LIAR_MODEL_BUNDLE=artifacts/roberta_s42 make api
# Local, without weights (mock predictor)
make api-mock

# Docker
make docker-build
make docker-run BUNDLE=$PWD/artifacts/roberta_s42   # or: make docker-run-mock
```

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"statement": "Says the unemployment rate has doubled since last year."}'
```

The response contains `predicted_label`, `probabilities` for all six labels, `model_version`, and a disclaimer: predictions reproduce historical LIAR/PolitiFact labels and are not an independent fact-check.

## Team workflow

Read [`AGENTS.md`](AGENTS.md) and [`docs/TEAM_HANDOFF.md`](docs/TEAM_HANDOFF.md) before working. The team commits directly to `main`; each file has one owner.

## Original proposal

The team's original proposal, **Can AI Detect Misinformation Without Relying on Keywords?**, and its editable LaTeX/BibTeX source are preserved in [`proposal/`](proposal/). See [`proposal/README.md`](proposal/README.md) for compilation instructions.
