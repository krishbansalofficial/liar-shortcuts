# 14-day execution plan
Project window: November 18–December 1, 2026.
Team: Krish Bansal, Anushka Nimbekar, Ishaan Gadkari, Omarfahdi Abed.

## Ownership
### Krish — transformer training and inference
Own RoBERTa-base fine-tuning, config/seeds, validation macro-F1 checkpoint selection, model bundle/inference contract, and reproducibility of the transformer run. Final integration and release belong to Omarfahdi. Per-file ownership: see `docs/TEAM_HANDOFF.md`.
Since 2026-11-27 (team agreement): also the serving predictor adapter (`serving.py`) and the controlled lexical probes (`probes.py`, flip rates).
Deliver: train_transformer.py, inference.py, serving.py, probes.py, config, model card, lexical-probe write-up.

### Anushka — data engineering and baselines
Own LIAR ingestion, schema validation, label mapping, official split integrity, preprocessing, TF-IDF + Logistic Regression/SVM, metadata-only baseline, leakage checks.
Deliver: data.py, labels.py, baselines.py, data dictionary.

### Ishaan — robustness and evaluation
Own metrics, per-class reports, confusion matrix, speaker-disjoint split, named-entity masking, robustness report. (Lexical probes moved to Krish on 2026-11-27; the report includes his results.)
Deliver: evaluation.py, robustness.py, tests and plots.

### Omarfahdi — API, deployment, tests, CI
Own FastAPI request/response, Dockerfile, CI, API tests, demo and deployment docs. (The model loader abstraction, `serving.py`, moved to Krish on 2026-11-27; api.py uses it.)
Deliver: api.py, Dockerfile, .github/workflows/ci.yml.

## Daily plan
| Day | Date | Shared milestone | Anushka | Krish | Ishaan | Omarfahdi |
|---|---|---|---|---|---|---|
| 1 | Nov 18 | Contracts + data access | Inspect TSV schema | Define config/interfaces | Evaluation protocol | API/CI design |
| 2 | Nov 19 | Data pipeline | Loader + label tests | Environment + logging | Metric API + split audit | CI + app skeleton |
| 3 | Nov 20 | First baseline | TF-IDF logistic | Transformer smoke test | Metrics/confusion matrix | Health endpoint |
| 4 | Nov 21 | Baseline comparison | SVM + metadata baseline | RoBERTa tokenization/train | Speaker-disjoint split | Model loader abstraction |
| 5 | Nov 22 | First results | Baseline report | First full RoBERTa run | Official-split evaluation | Mock API tests |
| 6 | Nov 23 | First checkpoint | Data edge cases | Validation checkpoint | Entity masking | Prediction endpoint |
| 7 | Nov 24 | Midpoint integration | Merge data/baselines | Publish checkpoint/bundle contract | Run masking evaluation | Integrate loader |
| 8 | Nov 25 | Robustness runs | Metadata analysis | Final seed(s) | Speaker-disjoint run | Docker build |
| 9 | Nov 26 | Counterfactual audit | Review lexical features | Generate probe predictions | Lexical edits/flip rates | API integration tests |
| 10 | Nov 27 | Evaluation freeze | Class-level error review | Model comparison | Final metrics/plots | CI hardening |
| 11 | Nov 28 | Report draft | Data/baseline section | Training section | Robustness/results | Deployment section |
| 12 | Nov 29 | Reproducibility | Docs cleanup | Clean reproduction | Verify metrics | Clean Docker/API test |
| 13 | Nov 30 | Demo + fixes | Resolve data issues | Finalize model card | Audit claims | Demo + docs |
| 14 | Dec 1 | v1.0 release | Review | Review | Final report | Tag + verify release |

**Reassignment, 2026-11-27 (team agreement).** From Day 10 on, Krish's column also covers the lexical edits and flip rates (previously Ishaan, Day 9) and the model loader (previously Omarfahdi, Days 4 and 7). Rows above are kept as originally planned. See `docs/TEAM_HANDOFF.md` for the live split.

## Scope gates
Must ship: official split loader, TF-IDF baseline, RoBERTa text model, metadata-only baseline, macro-F1 evaluation, entity masking, speaker-disjoint evaluation, FastAPI, Docker, tests, limitations.
Cut first if behind: multiple transformer seeds, bootstrap intervals, attribution methods, binary task, subject-disjoint split, UI.
Never cut: test isolation, baseline, reproducibility, honest limitations.

## Milestones
Day 2: loader and split checks pass. Day 5: baseline reproducible. Day 7: transformer integrated. Day 10: required evaluations generated. Day 12: clean-checkout reproduction. Day 14: API and release verified.
