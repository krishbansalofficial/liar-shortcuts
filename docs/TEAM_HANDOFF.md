# Team and coding-agent handoff

## Shared kickoff prompt
You are contributing to liar-shortcuts, a 14-day ML engineering project. Read README.md, AGENTS.md, docs/PLAN_14_DAYS.md, and docs/EXPERIMENT_PROTOCOL.md before coding.

The question: does LIAR classification rely on statement content or shortcuts such as speaker, named entities, topic, and cue words? Deliver a reproducible TF-IDF baseline, RoBERTa-base text classifier, metadata-only baseline, robustness evaluations, and Dockerized FastAPI inference.

Rules: stay in your assigned modules; preserve official splits; no test-set tuning; no raw data/checkpoints/secrets in Git; do not fabricate metrics; add tests; open a feature branch/PR; document exact commands, results, assumptions and limitations. If an interface is unclear, propose it in docs/INTERFACES.md first.

## Anushka — data pipeline + baselines
Implement LIAR TSV loader, schema validation, canonical six-label mapping, split size/overlap checks, TF-IDF + Logistic Regression, optional LinearSVC, and metadata-only baseline. Guard against label leakage in speaker credit-history fields. Deliver src/liar_shortcut_audit/data.py, labels.py, baselines.py, tests/test_data.py, docs/DATA_DICTIONARY.md. Do not implement transformer/API/robustness. Acceptance: expected official split sizes 10,269/1,284/1,283 for matching release; deterministic mapping; metrics logged.

## Krish — transformer training + integration
Implement reproducible config, RoBERTa-base fine-tuning on statement text only, validation macro-F1 checkpoint selection, run logging, model bundle and inference helper. Coordinate bundle contract with Omarfahdi. Deliver train_transformer.py, inference.py, configs/roberta_base.yaml, tests, model card. Do not implement data loader/API/perturbation suite. Smoke test before full training; never tune on test.

## Ishaan — evaluation + robustness
Implement accuracy, macro precision/recall/F1, per-class metrics, confusion matrix; evaluate saved predictions; entity masking; speaker-disjoint split; documented lexical probes and flip-rate analysis; plots/report. Deliver evaluation.py, robustness.py, tests, docs/ROBUSTNESS_PROTOCOL.md. Do not train models or build API. Clearly distinguish stress-test results from official test results.

## Omarfahdi — API + deployment + CI
Implement FastAPI /health and /predict, validation, class probabilities, model version, non-fact-checking disclaimer, mockable model loader, Dockerfile, .dockerignore, GitHub Actions lint/tests, demo and deployment docs. Coordinate model bundle format with Krish. Deliver api.py, serving.py, tests/test_api.py, Dockerfile, .github/workflows/ci.yml. API tests must not download weights.

## Merge order
1. Anushka freezes labels/data schema.
2. Krish and Ishaan align label order and prediction artifact format.
3. Krish publishes bundle contract; Omarfahdi integrates loader.
4. Ishaan consumes baseline and transformer predictions.
5. Omarfahdi completes API/Docker.
6. Krish runs clean-checkout integration and release audit.
