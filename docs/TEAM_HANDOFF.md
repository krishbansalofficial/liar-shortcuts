# Team and coding-agent handoff

**This file is the live project status board and source of truth for ownership, completed work, results, blockers, and remaining work.** Keep it updated throughout the project—not just at kickoff.

## Mandatory start-of-session procedure (every person and every coding agent)
Before doing any work, everyone works directly on `main`. Run:

```bash
git checkout main
git pull --ff-only origin main
```

Do not create feature branches or pull requests for this project. Make focused commits directly on `main`, and coordinate before editing another person's owned files.

Then read, in this order:
1. `AGENTS.md`
2. This file: `docs/TEAM_HANDOFF.md`
3. `docs/PLAN_14_DAYS.md`
4. The relevant protocol/interface docs for your task.

Do not rely on an old chat prompt or a previous agent's summary. **Always pull the latest main and re-check this handoff file at the start of each work session and before starting a new task.** The board may have changed while you were working.

Before every push, first commit your own completed change, then fetch and pull the latest `main`, inspect for conflicts, resolve them, run relevant tests, and only then push. Never force-push. If another teammate pushed while you were working, integrate their changes before pushing your own.

## Project goal and two-week boundary
Determine whether six-class LIAR classification depends on statement semantics or shortcuts such as speaker identity, named entities, topic, and lexical cues. Build a reproducible baseline, a RoBERTa-base text-only classifier, a metadata-only comparator, robustness evaluations, and a small Dockerized FastAPI inference service.

The 14-day window is November 18–December 1, 2026. Prioritize a complete, defensible end-to-end result over extra experiments. Do not expand scope without team agreement.

## Ownership: four independent workstreams
Each person owns their workstream end-to-end, including implementation, tests, documentation, and direct commits to `main`. **Krish is not the default integrator, tester, or project manager for everybody else's work.** Each owner must deliver working code, verify it, commit it, and write a concise handoff.

### File ownership map — exactly one owner per file
Updated 2026-11-27 with the accepted three-way split: `serving.py` and `tests/test_serving.py` moved from Omarfahdi to Krish; the lexical probes (`probes.py`) moved from Ishaan to Krish.

No two people edit the same file. If you need a change in a file you do not own, ask its owner (add the request to the handoff) instead of editing it. Reviewers comment; they do not edit.

| Owner | Files they alone edit |
|---|---|
| Anushka | `src/liar_shortcut_audit/data.py`, `labels.py`, `baselines.py`; `tests/test_data.py`, `tests/test_labels.py`, `tests/test_baselines.py`; `configs/baseline_*.yaml`; `data/README.md`; `docs/DATA_DICTIONARY.md`; `docs/INTERFACES.md` sections **Canonical labels** and **Data loader**; `docs/report/data_baselines.md` |
| Krish | `src/liar_shortcut_audit/train_transformer.py`, `inference.py`, `serving.py`, `probes.py`; `tests/test_train_transformer.py`, `tests/test_inference.py`, `tests/test_serving.py`, `tests/test_probes.py`; `configs/roberta_*.yaml`; `docs/MODEL_CARD.md`; `docs/INTERFACES.md` section **Model bundle**; `docs/report/training.md`, `docs/report/lexical_probes.md`; `report/` (LaTeX final report: Krish maintains the file, each section is written by the owner named in its `% OWNER:` comment) |
| Ishaan | `src/liar_shortcut_audit/evaluation.py`, `robustness.py`; `tests/test_evaluation.py`, `tests/test_robustness.py`; `docs/EXPERIMENT_PROTOCOL.md`, `docs/ROBUSTNESS_PROTOCOL.md`; `docs/INTERFACES.md` section **Prediction artifact**; results plots/tables; `docs/report/results.md` and the assembled final report |
| Omarfahdi | `src/liar_shortcut_audit/api.py`, `__init__.py`; `tests/test_api.py`, `tests/test_placeholder.py`; `pyproject.toml`, `Makefile`, `Dockerfile`, `.dockerignore`, `.gitignore`, `.env.example`, `.github/`; `README.md`; `docs/DEPLOYMENT.md`; `docs/INTERFACES.md` section **API**; `docs/report/deployment.md`; release tag |

**Append-only shared files** (each person adds only their own dated entries, never edits others'): `docs/TEAM_HANDOFF.md` progress log and own status-board row, `docs/EXPERIMENT_LOG.md`.
**Frozen:** `proposal/`, `AGENTS.md`, `docs/PLAN_14_DAYS.md` (change only with team agreement).
**Dependencies:** need a new package? Ask Omarfahdi to add it to `pyproject.toml`.
**Contracts:** each contract has one author (listed above); affected owners review and approve but do not edit.

### Anushka Nimbekar — data pipeline and classical baselines
**Owns:** data ingestion, schema, label mapping, split integrity, text preprocessing, TF-IDF + Logistic Regression, optional LinearSVC, metadata-only baseline, data dictionary.

**Tasks**
- Inspect the actual LIAR release files and document the TSV column schema before implementing assumptions.
- Implement deterministic train/validation/test loading and six-class mapping.
- Add checks for row counts, missing values, duplicate IDs, label validity, and split overlap.
- Implement text-only TF-IDF baseline and metadata-only baseline; document exactly which fields each uses.
- Audit metadata fields for label leakage. Exclude fields that encode historical truth/credit counts from any claim that they are harmless metadata; report them separately if tested.
- Save prediction files in the shared format and log metrics with split, seed, and model name.

**Deliverables:** `data.py`, `labels.py`, `baselines.py`, data tests, `docs/DATA_DICTIONARY.md`, baseline predictions/results.

**Does not own:** transformer training, robustness experiments, API, Docker.

**Acceptance:** official split preserved; label mapping tested; deterministic loader; baseline can be reproduced from documented commands; no silent leakage.

### Krish Bansal — transformer model and ML experiment
**Owns:** RoBERTa-base text-only fine-tuning, model-side reproducibility, the serving predictor adapter, and the lexical/cue-word probes—not everybody else's integration work.

**Tasks**
- Implement config-driven training with fixed seeds and documented dependencies.
- Train on statement text only for the primary semantic model. Do not add speaker or metadata fields to this model.
- Select checkpoints using validation macro-F1 only.
- Save model/tokenizer artifacts outside Git and publish a documented model-bundle contract for the API owner.
- Export validation and test predictions in the shared prediction schema after evaluation protocol is frozen.
- Document training time, hardware, hyperparameters, selected checkpoint, and known limitations.
- Run a small smoke test before committing to a full run; communicate compute or memory blockers early.
- Train extra seeds (43, 44) and report mean and std of validation and test macro-F1.
- *(from Omarfahdi, 2026-11-27)* Provide `serving.py`: `load_predictor(bundle_dir)` and `MockPredictor`, with the same output shape as `ModelBundle.predict`, so the API tests never load weights.
- *(from Ishaan, 2026-11-27)* Run controlled lexical/cue-word probes on RoBERTa and TF-IDF and report prediction flip rates. Change one factor per probe. Document the procedure and results in `docs/report/lexical_probes.md`.

**Deliverables:** `train_transformer.py`, `inference.py`, `serving.py`, `probes.py`, `configs/roberta_*.yaml`, their tests, model card, prediction and probe artifacts (outside Git), `docs/report/training.md`, `docs/report/lexical_probes.md`.

**Does not own:** data loader, classical baselines, metrics module, entity masking, speaker-disjoint test, final results report, API endpoints, Docker, CI, or final project integration.

**Acceptance:** a clean, reproducible training command; validation-only model selection; model bundle loads through the agreed interface; no weights or private data committed.

### Ishaan Gadkari — evaluation, robustness, and results report
**Owns:** evaluation protocol, robustness experiments, quantitative comparison, and results narrative.

**Tasks**
- Implement accuracy, macro precision/recall/F1, per-class metrics, and confusion matrix.
- Define and implement speaker-disjoint evaluation as a separate stress test; document how the split is constructed.
- Implement named-entity masking with a documented, repeatable procedure.
- Include Krish's lexical-probe results (`docs/report/lexical_probes.md`, `artifacts/probes/`) in the final results report. *(The probes moved to Krish on 2026-11-27.)*
- Consume prediction artifacts from Anushka and Krish; do not retrain their models or change their training code.
- Produce concise plots/tables and interpret what the results do and do not establish.
- Keep official test-set results separate from stress tests and exploratory validation results.

**Deliverables:** `evaluation.py`, `robustness.py`, tests, `docs/ROBUSTNESS_PROTOCOL.md`, final results tables/plots and report section.

**Does not own:** model training, data pipeline, API, Docker.

**Acceptance:** metrics reproducible from saved predictions; perturbations documented; no test-set tuning; conclusions match evidence.

### Omarfahdi Abed — API, packaging, CI, and release integration
**Owns:** application integration and release engineering. This is the integration owner, not Krish.

**Tasks**
- Implement FastAPI `/health` and `/predict` endpoints with request validation and class probabilities.
- Use Krish's `serving.py` (`load_predictor`, `MockPredictor`, `DISCLAIMER`) in `api.py`. API tests use `MockPredictor`, so they never download model weights. *(The loader moved to Krish on 2026-11-27.)*
- Add a clear disclaimer: outputs reproduce historical LIAR dataset labels and are not an independent fact-check.
- Finish Dockerfile and .dockerignore; document local run commands and an example request/response.
- Configure GitHub Actions for linting and tests; keep CI lightweight and deterministic.
- Integrate approved model artifacts/configuration through documented local paths or artifact storage; never commit model weights.
- Own the release checklist and coordinate merge order. Ask owners for fixes rather than silently taking over their modules.

**Deliverables:** `api.py`, API tests, Dockerfile, CI workflow, `docs/DEPLOYMENT.md`, demo instructions, release checklist.

**Does not own:** model training, dataset pipeline, robustness experiments.

**Acceptance:** API tests pass without downloading weights; Docker builds; health and prediction endpoints behave as documented; CI passes.

## Shared interfaces and coordination
- Dataset loader returns one consistent representation; Anushka documents it in `docs/INTERFACES.md`.
- Label order is fixed in `labels.py`; no owner may independently redefine it.
- Prediction artifact schema must include example ID, gold label (where permitted), predicted label, per-class probabilities, split, model name, and seed. Ishaan writes the exact schema; Anushka and Krish approve it before producing artifacts.
- Krish publishes the model-bundle contract; Omarfahdi confirms it can be loaded by the service before full training.
- Anushka owns data and baseline code; Krish owns transformer code; Ishaan owns evaluation/robustness code; Omarfahdi owns service/CI/release code. Do not edit another owner's files without asking first.
- Shared interface changes must be proposed in `docs/INTERFACES.md` and approved by affected owners before implementation.

## Proposed work split for the remaining days (Krish, 2026-11-27) — accepted
**Status: ACCEPTED (2026-11-27).** All four team members agreed, as relayed by Krish. The ownership map and role sections above are updated to match. Ishaan and Omarfahdi: please add a one-line confirming entry to the log for the record.

**Why:** Anushka's workstream is done (3fac894, 932808c), so the remaining work is split three ways. Most of the remaining work currently sits with Ishaan and Omarfahdi, while Krish's model is trained. Krish takes the tasks that need only his own model and Anushka's already-committed code.

**Rule: Krish's work does not wait on anyone else's future commits.** It builds only on code that is already on `main`, on contracts Krish owns, and on his own artifacts. Concretely:
- **Prediction artifacts:** Krish exports in the current draft schema in `docs/INTERFACES.md` (`example_id, gold_label, predicted_label, probabilities, model_name, split, seed`). This is the same format Anushka's files use. If Ishaan later changes the schema, Ishaan converts the existing files; Krish does not need to re-run.
- **Model freeze:** Krish freezes his own model (checkpoint selected by validation macro-F1 only), then exports test predictions once. No one else's sign-off is needed for this step.
- **Metrics:** Krish computes the metrics he reports with scikit-learn in his own files. He does not wait for `evaluation.py`. Ishaan's module stays the authoritative source for the final report.
- **Bundle contract:** Krish owns it (`docs/INTERFACES.md`, "Model bundle"). Omarfahdi consumes it. Requests for changes go in this log.
- **Dependencies:** PyYAML is already installed as a dependency of `transformers`. Adding `pyyaml` explicitly to `pyproject.toml` is still requested from Omarfahdi but does not block Krish.

**Remaining work, divided three ways (about 4 tasks each)**

| Krish | Ishaan | Omarfahdi |
|---|---|---|
| 1. Finish RoBERTa: commit, re-run from the clean commit, freeze the model, export validation and test predictions | 1. `evaluation.py`: accuracy, macro P/R/F1, per-class metrics and confusion matrix for every model's prediction files | 1. `api.py`: `/health` and `/predict` with request validation and the disclaimer |
| 2. Extra RoBERTa seeds (43, 44): mean and std of validation and test macro-F1 | 2. Speaker-disjoint stress test (split construction and results) | 2. Dockerfile, `.dockerignore`, and a working `docker build` / `docker run` |
| 3. **(moved from Omarfahdi)** `serving.py`: a predictor that loads the model bundle, plus a mock predictor for the API tests, plus `tests/test_serving.py` | 3. Named-entity masking: procedure, manual audit sample, and results for TF-IDF and RoBERTa | 3. CI (lint and tests, no weight downloads), `pyproject.toml` dependencies including `pyyaml` |
| 4. **(moved from Ishaan)** Lexical/cue-word probes: edited examples with rationale, flip rates for RoBERTa and TF-IDF (using Anushka's committed `baselines.py`), and a write-up | 4. Results tables/plots, `docs/report/results.md`, and assembly of the final report | 4. `docs/DEPLOYMENT.md`, README run instructions, release checklist and tag |

**File ownership changes (applied)**
- `src/liar_shortcut_audit/serving.py` and `tests/test_serving.py` move from Omarfahdi to Krish. Omarfahdi's `api.py` imports the predictor from `serving.py`.
- New Krish-owned files: `src/liar_shortcut_audit/probes.py`, `tests/test_probes.py`, `docs/report/lexical_probes.md`. Item 5 of `docs/ROBUSTNESS_PROTOCOL.md` stays Ishaan's file. Krish follows it and documents his procedure in `docs/report/lexical_probes.md`.
- Everything else in the ownership map is unchanged.

**Interfaces Krish publishes for the others**
- `serving.py`: `load_predictor(bundle_dir) -> Predictor` and `MockPredictor()`. Both expose `.predict(texts) -> [{"predicted_label", "probabilities": {label: p}}]` and `.model_version`, matching `ModelBundle.predict`.
- Probe results: JSONL in the same prediction schema, with `split` set to `probe-original` or `probe-edited`, plus a pairs file mapping each edited example to its original.

## Live status board — update this as work happens
Use **Not started / In progress / Blocked / In review / Done**. A task is not Done until its commit is on `main` and its acceptance checks are recorded.

| Owner | Workstream | Status | Completed / evidence | Remaining work / next action | Blocker / dependency |
|---|---|---|---|---|---|
| Anushka | Data loader, schema, labels, split audit | Done (3fac894) | LIAR v1.0 fetched and SHA-256 verified; `labels.py` frozen; `data.py` loader + audit; 42 tests pass, ruff clean; `docs/DATA_DICTIONARY.md`, INTERFACES sections | Review the prediction schema once Ishaan freezes it | None |
| Anushka | TF-IDF and metadata baselines | In review | 5 baselines run (seed 42). Test macro-F1: TF-IDF LogReg 0.251, metadata-only 0.248, metadata + credit (leakage diagnostic) 0.380. Predictions in `artifacts/baselines/`. | Reproduced from 3fac894 (byte-identical predictions). Next: hand predictions to Ishaan; class-level error review | Prediction schema approval (Ishaan); PyYAML dependency (Omarfahdi) |
| Krish | RoBERTa training, inference, serving adapter, lexical probes | Done (4a8d5af, d911451 + fix commit) | 3 seeds re-run from clean commit d911451: predictions byte-identical; test macro-F1 0.279 +/- 0.011 (seed 42: 0.283); `serving.py`; lexical probes; RoBERTa speaker-disjoint 10-fold runs (2026-12-01): 0.273 disjoint vs 0.276 random pooled macro-F1; 97 tests pass, ruff clean | Support Ishaan/Omarfahdi with bundle questions | None |
| Ishaan | Metrics and robustness suite | Done (36f12e4) | Metrics, entity masking, speaker-disjoint 10-fold and seen/unseen runs complete; plots, `docs/report/results.md` and `docs/report/final_report.md` drafted; 97 tests pass, ruff clean | None | None |
| Omarfahdi | FastAPI, Docker, CI, release | In review (tasks 1–3 done; task 4 docs done, tag pending) | `api.py` `/health` + `/predict` on `serving.py`; 17 API tests, 74 total pass, ruff clean; Docker image builds and passes mock / tiny-bundle / no-model smoke tests; CI green on GitHub (run 46328750882: test + docker jobs pass); real `roberta_s42` served in Docker (2026-11-30); `pyyaml>=6` added; `docs/DEPLOYMENT.md`, README, release checklist | Run release checklist and tag v1.0.0 on Dec 1, once every row is Done | Other workstreams finishing (release tag only) |

**Important:** The statuses above are kickoff defaults, not claims that work has been attempted. Owners must replace them with verified progress.

## Required progress update format
Every owner updates their row and adds a dated entry below whenever they finish a meaningful task, discover a blocker, produce a result, or change the remaining-work estimate. Include evidence; do not write only "done".

```markdown
### YYYY-MM-DD — Name — Workstream
- Status: In progress / Blocked / In review / Done
- Completed:
- Files changed:
- Commands run:
- Tests and results:
- Experiment results (include split, seed, model, metric; or "not run"):
- Remaining:
- Blockers/dependencies:
- Commit (hash/link):
```

Do not overwrite another person's progress entry. Append your own dated entry. If a result changes, explain why and preserve the previous result context.

## Integration sequence
1. Anushka commits the data schema, labels, and loader contract to main; notify the team when ready.
2. Omarfahdi commits the mock API and CI skeleton to main after syncing; coordinate around shared files.
3. Krish and Ishaan finalize the prediction artifact contract with Anushka.
4. Krish commits transformer implementation and publishes the bundle contract.
5. Ishaan runs final evaluation/robustness on frozen prediction artifacts.
6. Omarfahdi integrates the model adapter and completes Docker/release.
7. Each owner fixes issues in their own workstream; Omarfahdi coordinates release verification.
8. All owners review the final report for correctness in their domain.

## Definition of done
- Official train/validation/test split preserved; test set untouched until final evaluation.
- Text-only TF-IDF and RoBERTa models plus metadata-only baseline are reproducible.
- Macro-F1, accuracy, per-class metrics, and confusion matrix reported.
- Named-entity masking, speaker-disjoint stress test, and lexical probe results documented.
- FastAPI and Docker run from documented instructions; CI and tests pass.
- Model card, data dictionary, experiment log, limitations, and release notes complete.
- No fabricated results, committed raw data, credentials, or model weights.

### 2026-11-18 — Krish — Team coordination (file ownership)
- Status: In review (team please confirm)
- Completed: Added a one-owner-per-file ownership map to this handoff; fixed `docs/PLAN_14_DAYS.md`, which still listed Krish as final integrator / release tagger (now Omarfahdi, matching this handoff); prediction-artifact schema now has a single author (Ishaan).
- Files changed: `docs/TEAM_HANDOFF.md`, `docs/PLAN_14_DAYS.md`
- Commands run: `git pull --ff-only origin main`
- Tests and results: not run (docs-only change)
- Experiment results: not run
- Remaining: each owner confirms their file list; objections go in this log.
- Blockers/dependencies: none
- Commit (hash/link): see `git log` for "Assign one owner per file"

### 2026-11-27 — Anushka — Data pipeline, labels and classical baselines
- Status: Data/labels Done (pending push); baselines In review.
- Completed:
  - **Data source:** downloaded LIAR v1.0 from the author release
    (`https://www.cs.ucsb.edu/~william/data/liar_dataset.zip`, zip SHA-256 `611c1add…54c7`)
    into the gitignored `data/raw/`.
  - **Schema check:** confirmed the 14-column schema, the row counts (10,269 / 1,284 / 1,283)
    and the six raw label strings against the actual files.
  - **Labels:** `labels.py` label order is frozen and the mapping helpers are added.
  - **Loader:** `data.py` provides a deterministic loader (`load_liar`, `load_liar_split`).
    It rejects malformed rows, unknown labels, empty statements, non-integer counts,
    duplicate IDs, cross-split ID overlap and wrong row counts. Missing values are `""`.
  - **Split audit:** `python -m liar_shortcut_audit.data` writes the audit report.
  - **Baselines:** `baselines.py` has five models: majority, TF-IDF+LogReg, TF-IDF+LinearSVC
    (calibrated), metadata-only LogReg, and metadata+credit LogReg (leakage diagnostic).
    They are fit on train only and selected by validation macro-F1. Each writes JSONL
    prediction files and `metrics.json`.
- Files changed:
  - Code: `src/liar_shortcut_audit/{labels,data,baselines}.py`
  - Tests: `tests/test_{labels,data,baselines}.py`
  - Config: `configs/baseline_default.yaml`
  - Docs: `data/README.md`, `docs/DATA_DICTIONARY.md`, `docs/INTERFACES.md` (Canonical
    labels and Data loader sections only), `docs/report/data_baselines.md`,
    `docs/EXPERIMENT_LOG.md`, this file.
- Commands run:
  - `python -m liar_shortcut_audit.data --data-dir data/raw`
  - `python -m liar_shortcut_audit.baselines --config configs/baseline_default.yaml`
  - `pytest -q`
  - `ruff check src tests`
- Tests and results:
  - 42 passed, including with DeprecationWarning and FutureWarning promoted to errors.
  - ruff is clean.
  - Re-running metadata_logreg and majority produced byte-identical prediction files.
- Experiment results (official split, seed 42; test macro-F1 / test accuracy; validation macro-F1 in parentheses):
  - majority: 0.057 / 0.208 (val 0.054)
  - tfidf_logreg: 0.251 / 0.251 (val 0.266), C=3, balanced
  - tfidf_linearsvc: 0.219 / 0.246 (val 0.243), C=0.3
  - metadata_logreg (no credit counts): 0.248 / 0.255 (val 0.274), C=0.03
  - metadata_credit_logreg (**leakage diagnostic, report separately**): 0.380 / 0.386 (val 0.384)
  - These were run from a working tree on top of 4bbcf5f that wasn't committed yet. They
    will be re-run from the committed code for clean provenance.
- Findings for the team:
  - **@Ishaan:** 84% of test rows (1,083 of 1,283) have a speaker seen in train.
  - **@Ishaan:** the TF-IDF model's top pants-fire n-grams include "obama", "obamas",
    "muslim" and "socialists". These are good targets for the lexical probes and the entity
    masking.
  - **@Krish:** the RoBERTa model must read only `statement`. `label_id` follows
    `labels.LABELS`.
  - **@everyone:** the credit counts are speaker snapshots that include labels from every
    split, so they leak labels even after the own-label adjustment. See
    `docs/DATA_DICTIONARY.md`.
- Requests:
  - **@Ishaan:** my prediction files follow the draft schema in `docs/INTERFACES.md`
    (`example_id`, `gold_label`, `predicted_label`, `probabilities` in canonical order,
    `model_name`, `split`, `seed`). Please confirm or freeze it.
  - **@Omarfahdi:** please add `pyyaml>=6` to `pyproject.toml`. The baseline CLI imports it
    lazily to read configs, and RoBERTa configs are YAML too. Tests don't need it.
- Remaining:
  - Re-run the baselines from the committed code.
  - Share the prediction files with Ishaan.
  - Do the class-level error review (Nov 27 in the plan).
- Blockers/dependencies: none blocking.
- Commit (hash/link): see `git log` for "Add LIAR data loader, label mapping and classical baselines".

### 2026-11-27 — Anushka — Baselines reproduced from the commit
- Status: Data/labels Done. Baselines In review, pending Ishaan's schema approval.
- Completed:
  - Pushed the data/baselines work as 3fac894.
  - Re-ran every baseline from that commit. All 10 prediction files are byte-identical to
    the earlier run, so the results reported above stand.
  - Fixed the provenance "dirty tree" check, which falsely counted untracked files.
- Note: 3fac894 replaced 1a9f5b1, which had the same files. Only the commit message
  changed, and it was pushed with `--force-with-lease` before anyone else had pushed. If
  you pulled 1a9f5b1, run `git fetch && git reset --hard origin/main` (that commit only
  touched my files).
- Files changed: `src/liar_shortcut_audit/baselines.py` (dirty-tree check),
  `docs/EXPERIMENT_LOG.md`, this file.
- Commands run: `python -m liar_shortcut_audit.baselines --config configs/baseline_default.yaml`,
  `cmp` against the run-1 predictions, `pytest -q`, `ruff check src tests`.
- Remaining: hand the predictions to Ishaan; do the class-level error review.
- Blockers/dependencies: prediction schema approval (Ishaan); PyYAML in `pyproject.toml` (Omarfahdi).
- Commit (hash/link): see `git log` for "Record clean baseline reproduction".

### 2026-11-19 — Krish — RoBERTa training and inference
- Status: In progress (code + tests done locally, not yet committed)
- Completed: Config-driven text-only RoBERTa training loop (plain PyTorch, no `accelerate`), validation-macro-F1 checkpoint selection (ties keep earlier epoch), model-bundle save/load with label-order validation, JSONL prediction export, CLI guard requiring `--allow-test` for test-split export. Proposed the bundle contract in `docs/INTERFACES.md` ("Model bundle").
- Files changed: `src/liar_shortcut_audit/train_transformer.py`, `src/liar_shortcut_audit/inference.py`, `tests/test_train_transformer.py`, `tests/test_inference.py`, `configs/roberta_base.yaml` (added run_name, warmup_ratio, max_grad_norm, fp16), `docs/INTERFACES.md` (Model bundle section only), `docs/MODEL_CARD.md` (training procedure).
- Commands run: `PYTHONPATH=src python -m pytest -q tests`
- Tests and results: 9 passed (tiny random RoBERTa + word-level tokenizer built locally; no downloads). Smoke test asserts training only requests `train` and `validation` splits.
- Experiment results: not run (no real data loader yet; no GPU torch build).
- Remaining: smoke run on real LIAR (1 epoch, small subset) → full run seed 42 → export validation predictions → test predictions only after freeze → fill model card + `docs/report/training.md`.
- Blockers/dependencies:
  - **Anushka:** `load_liar_split` must accept split names `train` / `validation` / `test`, return canonical label strings in `label`, and include an example-ID column (exporter default `--id-column id`). Please confirm or tell me your names.
  - **Ishaan:** exporter writes `example_id, gold_label, predicted_label, probabilities (list, canonical order), model_name, split, seed` per the current Prediction-artifact draft. Confirm or amend.
  - **Omarfahdi:** please confirm the bundle contract. Also request: add `pyyaml` explicitly to `pyproject.toml` (currently only transitive via transformers).
  - **Compute:** local torch is `2.15.0+cpu` despite an RTX 4070; need a CUDA build before the full run.
- Commit (hash/link): not committed yet.

### 2026-11-27 — Krish — RoBERTa training and inference
- Status: In progress (full run done; code not yet committed)
- Completed:
  - Pulled 3fac894 and 932808c and adapted to Anushka's loader. It uses split names `train`/`validation`/`test` and the `example_id` column. Label encoding now reuses `labels.encode_labels`; I removed my duplicate.
  - Downloaded LIAR v1.0 from the URL in `data/README.md`. The zip SHA-256 `611c1add…54c7` matches Anushka's, and `python -m liar_shortcut_audit.data` passes.
  - Added `configs/roberta_smoke.yaml` (1 epoch, 512 training rows) and the `max_train_examples` config key, for smoke runs only.
  - Smoke run, then the full run, then validation predictions exported in the draft prediction schema.
- Files changed: `train_transformer.py`, `inference.py`, `tests/test_{train_transformer,inference}.py`, `configs/roberta_{base,smoke}.yaml`, `docs/MODEL_CARD.md`, `docs/INTERFACES.md` (Model bundle only), `docs/report/training.md`, `docs/EXPERIMENT_LOG.md` (appended), this file.
- Environment: Python 3.11 venv at `~/.venvs/liar` with torch 2.14.1+cu126 and transformers 5.23.0. Global Python 3.15 with cu126 torch crashed natively in `from_pretrained`, so I'm not using it.
- Commands run:
  - `python -m pytest -q`: 49 passed
  - `ruff check src tests`: clean
  - `python -m liar_shortcut_audit.train_transformer --config configs/roberta_base.yaml --data-dir data/raw --output-dir artifacts/roberta_s42`
  - `python -m liar_shortcut_audit.inference --bundle artifacts/roberta_s42 --data-dir data/raw --split validation --out artifacts/predictions/roberta_s42_validation.jsonl`
- Experiment results (official split, seed 42, roberta-base text-only, **validation only**):
  - epoch 1: macro-F1 0.196, acc 0.241
  - epoch 2: macro-F1 0.243, acc 0.262
  - **epoch 3 (selected): macro-F1 0.281, acc 0.287**
  - Per-class val F1: pants-fire 0.284, false 0.339, barely-true 0.210, half-true 0.288, mostly-true 0.305, true 0.263.
  - Test: **not run.**
  - For comparison (Anushka's validation macro-F1): tfidf_logreg 0.266, metadata_logreg 0.274.
- Notes:
  - The first full run stopped silently after epoch 2; the cause is unknown because my output filter hid it. The re-run completed with exit 0 and reproduced epochs 1–2 exactly.
  - Provenance: the bundle records commit 932808c, but my changes were uncommitted. I'll re-run from the committed code.
  - Validation F1 was still rising at epoch 3. More epochs could be tried on validation only; that is not done.
- Remaining: commit; re-run from that commit; give `artifacts/predictions/roberta_s42_validation.jsonl` to Ishaan; export test predictions once Ishaan freezes the schema and the model is frozen; extra seeds if time allows.
- Blockers/dependencies: Ishaan's prediction-schema freeze; Omarfahdi's bundle-contract confirmation and `pyyaml` in `pyproject.toml`.
- Commit (hash/link): not committed yet.

### 2026-11-27 — Krish — Proposed three-way split of the remaining work
- Status: Proposed. Awaiting confirmation from Ishaan and Omarfahdi.
- Completed: Added the section "Proposed work split for the remaining days" above the status board.
  - It divides the remaining work among Krish, Ishaan and Omarfahdi, about 4 tasks each.
  - It moves `serving.py` (from Omarfahdi) and the lexical probes (from Ishaan) to Krish.
  - It states the rule that Krish's work builds only on code already on `main` and on his own contracts and artifacts.
  - I did not edit Ishaan's or Omarfahdi's status rows or their role descriptions.
- Files changed: this file only.
- Commands run: `git fetch origin` (no new commits).
- Tests and results: not run (docs-only change).
- Experiment results: not run.
- Remaining: **Ishaan and Omarfahdi:** please confirm or object in a dated entry. Once both confirm, the ownership map is updated to match.
- Blockers/dependencies: confirmation from Ishaan and Omarfahdi, for the ownership moves only. Krish's RoBERTa tasks (1 and 2) go ahead regardless.
- Commit (hash/link): not committed yet.

### 2026-11-27 — Krish — All assigned tasks implemented (accepted three-way split)
- Status: In review. Everything is implemented and verified locally. It moves to Done once committed to `main`.
- Completed (numbered as in the accepted split):
  1. **RoBERTa finished.**
     - Models frozen by validation macro-F1, then validation and test predictions exported once per seed.
     - `bundle.json` now records `git_dirty_src_or_configs`.
  2. **Seeds 43 and 44 trained.** Test macro-F1 is 0.279 +/- 0.011 over seeds 42/43/44 (seed 42, the primary: 0.283).
  3. **`serving.py` added**, with `tests/test_serving.py`.
     - `load_predictor(bundle_dir)`, `MockPredictor`, `DISCLAIMER`, and a `Predictor` protocol.
     - The mock has the same output shape as the real predictor; the tests check this.
     - The interface is documented in `docs/INTERFACES.md` (Model bundle -> Serving adapter).
  4. **`probes.py` added**, with `tests/test_probes.py` and `docs/report/lexical_probes.md`.
     - Six single-factor probes on official test, for RoBERTa (3 seeds) and TF-IDF.
     - Main result: the "Obama" edits flip 26-29% of RoBERTa predictions, while party swaps flip 5%, the same as the control.
- Docs updated for the accepted split:
  - `AGENTS.md` (ownership list).
  - `docs/PLAN_14_DAYS.md` (ownership, plus a dated reassignment note; past days are not rewritten).
  - This file: ownership map, role sections, split status ACCEPTED, and the Remaining-work column in the Ishaan and Omarfahdi rows. Their status and evidence columns are untouched.
- Also updated: `docs/MODEL_CARD.md` (Evaluation), `docs/report/training.md`, `docs/EXPERIMENT_LOG.md` (appended).
- Commands run:
  - `python -m pytest -q`: 55 passed
  - `ruff check src tests`: clean
  - `python -m liar_shortcut_audit.train_transformer ... --seed {43,44}`
  - `python -m liar_shortcut_audit.inference ... --split {validation,test} [--allow-test]`
  - `python -m liar_shortcut_audit.probes --split test --allow-test ...`
- Experiment results: see the table in `docs/report/training.md` and the probe table in `docs/report/lexical_probes.md`.
- **@Anushka (for information; your results are not changed):** re-running your TF-IDF grid search on Python 3.11 / numpy 2.4.6 selects C=10, not C=3. The validation scores are a near-tie (0.2669 vs 0.2655). Consider noting this in `data_baselines.md`. My probes use your recorded C=3, which reproduces your 0.251 exactly.
- **@Omarfahdi:**
  - `api.py` should import `load_predictor`, `MockPredictor` and `DISCLAIMER` from `serving.py`.
  - Bundles are at `artifacts/roberta_s42` (primary).
- **@Ishaan:**
  - RoBERTa predictions are at `artifacts/predictions/roberta_s{42,43,44}_{validation,test}.jsonl`, in the draft schema.
  - Probe results are in `artifacts/probes/test/` and `docs/report/lexical_probes.md`.
  - For entity masking, you can call `ModelBundle.load(path).predict_proba(texts)` on masked statements.
- Remaining: commit and push; re-run training from the clean commit so `bundle.json` has a clean commit hash. Training is deterministic (epochs 1-2 of seed 42 reproduced exactly), so the numbers should not change.
- Blockers/dependencies: none.
- Commit (hash/link): not committed yet (waiting for Krish's go-ahead).

### 2026-11-27 — Krish — Clean re-run, review fixes, Done
- Status: Done.
- Completed:
  - Pushed 4a8d5af (code) and d911451 (docs).
  - Re-trained seeds 42, 43 and 44 from d911451. Every `bundle.json` now has `git_commit` d911451 and `git_dirty_src_or_configs: false`.
  - All 6 validation and test prediction files are **byte-identical** to the earlier runs, so every reported number stands.
  - The clean bundles replaced the old ones in `artifacts/roberta_s{42,43,44}/`.
- Two bugs found by an automated review of the commit, both now fixed:
  1. **`probes.apply_probe`** capitalised the first letter for every probe. A statement starting with a lowercase letter could therefore count as edited even when no probe pattern matched it.
     - Fix: only the regex edit decides whether a statement counts as edited, and the original's sentence case is kept.
     - Impact checked: 0 affected pairs in the test split. The re-run probe `summary.json` is byte-identical.
     - Regression test added.
  2. **`ModelBundle.load`** checked the label order only in `bundle.json`, not in the model's own `config.json` (`id2label`).
     - Fix: it now checks both.
     - Test added. All 3 real bundles pass.
- Commands run:
  - `python -m pytest -q`: 57 passed
  - `ruff check src tests`: clean
  - `train_transformer` and `inference` for seeds 42, 43, 44
  - `cmp` of the old and new prediction files
  - `probes` re-run and `cmp` of `summary.json`
- Experiment results: unchanged (see the entry above).
- Remaining: none assigned. I'll answer bundle and serving questions from Ishaan and Omarfahdi.
- Blockers/dependencies: none.
- Commit (hash/link): see `git log` for "Fix probe edit detection and check model head labels".

### 2026-11-29 — Omarfahdi — FastAPI, Docker, CI, release
- Status: In review. Tasks 1–3 of the accepted split are done; task 4 docs are done, the release tag is pending (Dec 1).
- Confirms the accepted three-way split (2026-11-27) and Krish's bundle and serving contract. `api.py` imports only `DISCLAIMER`, `MockPredictor`, `Predictor` and `load_predictor` from `serving.py`.
- Completed:
  1. **`api.py`**: `GET /health`, `POST /predict` with request validation (statement only, 1–2000 chars, not blank, extra fields such as `speaker` rejected) and the disclaimer on every prediction. Predictor chosen at startup: `LIAR_USE_MOCK=1` -> mock; `LIAR_MODEL_BUNDLE=<dir>` -> `load_predictor`; neither -> `/health` says `no_model` and `/predict` returns 503. A bad bundle path fails startup. `create_app(predictor=...)` lets tests inject the mock. Contract written in `docs/INTERFACES.md` (API section).
  2. **Docker**: CPU-only torch, non-root user, `HEALTHCHECK`, Hub offline, bundle mounted read-only at `/model`. `.dockerignore` excludes data, artifacts, weights, tests and docs.
  3. **CI**: CPU torch install, `HF_HUB_OFFLINE=1`, lint + tests, then a Docker build and container smoke test (mock). `pyproject.toml`: added `pyyaml>=6` (requested by Anushka and Krish).
  4. **Docs**: `docs/DEPLOYMENT.md` (run commands, example request/response, CI, release checklist), README quick start, `docs/report/deployment.md`. Makefile targets: `install-cpu`, `api-mock`, `docker-build`, `docker-run`, `docker-run-mock`. `.env.example` uses `LIAR_MODEL_BUNDLE`.
- Files changed: `src/liar_shortcut_audit/api.py`, `tests/test_api.py`, `pyproject.toml`, `Makefile`, `Dockerfile`, `.dockerignore`, `.gitignore`, `.env.example`, `.github/workflows/ci.yml`, `README.md`, `docs/DEPLOYMENT.md`, `docs/INTERFACES.md` (API section only), `docs/report/deployment.md`, this file (own row + this entry).
- Commands run:
  - `HF_HUB_OFFLINE=1 python -m pytest -q`: 74 passed
  - `ruff check src tests`: clean
  - `docker build -t liar-shortcut-audit:latest .`: succeeded (about 2.3 GB)
  - `docker run` with `LIAR_USE_MOCK=1`, with a tiny locally built bundle mounted at `/model`, with `LIAR_MODEL_BUNDLE=` (no model), and with nothing mounted; `curl` against `/health` and `/predict`
- Tests and results: all API tests pass. Container: mock and tiny bundle -> `/health` ok, `/predict` 200 with six probabilities and the disclaimer, blank statement 422; no model -> `no_model` and 503; nothing mounted -> startup fails as designed.
- Experiment results: not run (no model results are produced by this workstream).
- Environment: macOS arm64, Python 3.12 venv, torch 2.15.0 (CPU), transformers 5.24.1, fastapi 0.165.0.
- Remaining:
  - Confirm the GitHub Actions run is green after this push.
  - Serve the real `roberta_s42` bundle in Docker (release checklist item).
  - Run the release checklist in `docs/DEPLOYMENT.md` and tag `v1.0.0` on Dec 1, after every row is Done.
- Blockers/dependencies:
  - **@Krish:** please share a copy of `artifacts/roberta_s42` (or run `make docker-build && make docker-run` against it and record the `/health` output here) so the real-model container can be verified before the tag.
  - **@everyone:** `datasets` and `evaluate` are in `pyproject.toml` but nothing imports them. I left them in. Tell me if they can be removed (smaller image).
- Commit (hash/link): see `git log` for "Add FastAPI service, Docker image, CI and deployment docs".

### 2026-11-30 — Omarfahdi — CI verified
- Status: In review (unchanged; remaining items are the real-bundle container check and the Dec 1 tag).
- Completed: pushed 00444e3. GitHub Actions run 46328750882 passed: `test` (lint + 74 tests, CPU torch, Hub offline) and `docker` (build + mock container smoke test). Also re-ran the CI test steps locally in a clean `python:3.11-slim` container: ruff clean, 74 passed.
- Link: https://github.com/krishbansalofficial/liar-shortcuts/actions/runs/46328750882
- Remaining / blockers: unchanged from the 2026-11-29 entry (need `roberta_s42` from Krish; tag on Dec 1).
- Commit (hash/link): see `git log` for "Record green CI run".

### 2026-11-29 — Krish — `roberta_s42` bundle shared (answers Omarfahdi's blocker)
- Status: Done. Unblocks the real-model container check in `docs/DEPLOYMENT.md`.
- Completed: uploaded the seed-42 bundle as a file on the GitHub Release `model-roberta-s42` (private repo, collaborators only). It is **not** in Git history; weights stay out of Git as `AGENTS.md` requires.
  - Release: https://github.com/krishbansalofficial/liar-shortcuts/releases/tag/model-roberta-s42
  - File: `roberta_s42.zip`, 434,664,093 bytes, sha256 `d4ede54c79fae38397f5d6df373106d86b2e4cf9a172b4fa8c85f280e81b1922`
  - Provenance: `bundle.json` has `git_commit` d9114514416f, `git_dirty_src_or_configs: false`.
- How to download (from the repo root):
  1. `gh release download model-roberta-s42 -D artifacts`
  2. Check the hash: `sha256sum artifacts/roberta_s42.zip` (Windows: `certutil -hashfile artifacts\roberta_s42.zip SHA256`). It must match the value above.
  3. Unzip into `artifacts/`: `cd artifacts && unzip roberta_s42.zip` (or `python -m zipfile -e roberta_s42.zip .`). You should get `artifacts/roberta_s42/model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `bundle.json`, `training_summary.json`.
  4. Run it: `LIAR_MODEL_BUNDLE=artifacts/roberta_s42 make api`, or `make docker-run BUNDLE=$PWD/artifacts/roberta_s42`. `/health` should report `roberta-base-text-only@d9114514416f`.
- Commands run: `python -m zipfile -c roberta_s42.zip roberta_s42`; `gh release create model-roberta-s42`; `gh release upload model-roberta-s42 artifacts/roberta_s42.zip`; re-downloaded with `gh release download` and checked that the sha256 matches.
- Experiment results: not run (no new results).
- Remaining: none. Seeds 43/44 can be shared the same way if anyone needs them.
- Blockers/dependencies: none.
- Commit (hash/link): see `git log` for "Share roberta_s42 bundle via GitHub Release".

### 2026-11-30 — Omarfahdi — Real model served in Docker (blocker cleared)
- Status: In review. Only the release checklist and the v1.0.0 tag (Dec 1) remain.
- Completed: thanks @Krish. Downloaded `roberta_s42.zip` from the `model-roberta-s42` release; sha256 `d4ede54c…1922` matches Krish's entry; zip entries checked (all under `roberta_s42/`). `bundle.json`: `git_commit` d9114514416f, `git_dirty_src_or_configs: false`. Ran the image with the bundle mounted read-only at `/model`.
- Results: `/health` -> `ok`, `model_version` `roberta-base-text-only@d9114514416f`; Docker health check `healthy`; `/predict` 200 on three sample statements (six probabilities summing to 1, disclaimer present); blank statement 422. Service ready in about 4 s (CPU, macOS arm64).
- Note: the model version string is `roberta-base-text-only@…` (from `bundle.json` `model_name`), not `roberta-base@…`. Fixed in my docs (`DEPLOYMENT.md`, `INTERFACES.md` API section, `docs/report/deployment.md`).
- Commands run: `gh release download model-roberta-s42 -D artifacts`; `shasum -a 256`; `python -m zipfile -e`; `docker build`; `docker run -p 127.0.0.1:8000:8000 -v $PWD/artifacts/roberta_s42:/model:ro`; `curl` on `/health` and `/predict`.
- Experiment results: not run (sample predictions are a smoke test, not an evaluation).
- Remaining: release checklist in `docs/DEPLOYMENT.md` and the v1.0.0 tag on Dec 1, once every status row is Done.
- Blockers/dependencies: none for my workstream. The tag waits on the other workstreams.
- Commit (hash/link): see `git log` for "Verify real RoBERTa bundle in Docker".

### 2026-11-29 — Krish — `roberta_s43` and `roberta_s44` bundles shared
- Status: Done. Same method as `roberta_s42` (entry above): GitHub Release files on the private repo, not in Git history.
- Completed:
  | Seed | Release | File(s) | sha256 of the zip |
  |---|---|---|---|
  | 43 | [model-roberta-s43](https://github.com/krishbansalofficial/liar-shortcuts/releases/tag/model-roberta-s43) | `roberta_s43.zip.part0` … `part4` (rejoin first; 502,188,053 bytes joined, uncompressed zip) | `06eaf6ef59c067b6eb6ed574e0c71d1fb8871e5788e12ff4b8cc4ca4444a2b1e` |
  | 44 | [model-roberta-s44](https://github.com/krishbansalofficial/liar-shortcuts/releases/tag/model-roberta-s44) | `roberta_s44.zip` (434,460,849 bytes) | `8fa668192ec121e0f5649414440e920483ad16c385a4a95bdc461fa0b7423e31` |
  - Provenance for both: `bundle.json` has `git_commit` d9114514416f, `git_dirty_src_or_configs: false`.
  - Why s43 is split: the single ~500 MB upload failed 10 times with `tls: bad record MAC` on my connection (s42 and s44 went through). 100 MB parts uploaded fine.
- How to download (from the repo root):
  1. s44: `gh release download model-roberta-s44 -D artifacts`
  2. s43: `gh release download model-roberta-s43 -D artifacts`, then rejoin:
     - bash: `cat artifacts/roberta_s43.zip.part{0..4} > artifacts/roberta_s43.zip`
     - Windows cmd: `copy /b artifacts\roberta_s43.zip.part0+artifacts\roberta_s43.zip.part1+artifacts\roberta_s43.zip.part2+artifacts\roberta_s43.zip.part3+artifacts\roberta_s43.zip.part4 artifacts\roberta_s43.zip`
  3. Check the hash against the table (`sha256sum` or `certutil -hashfile <zip> SHA256`).
  4. `cd artifacts && unzip roberta_s43.zip && unzip roberta_s44.zip` (or `python -m zipfile -e <zip> .`).
- Commands run: `python -m zipfile -c` (s44), `zipfile.ZIP_STORED` + 100 MB split (s43), `gh release create` / `gh release upload`. Verified by downloading again: s44 hash matches; s43 parts rejoined match the hash and pass `python -m zipfile -t`.
- Experiment results: not run (no new results).
- Remaining: none.
- Blockers/dependencies: none.
- Commit (hash/link): see `git log` for "Share roberta_s43 and roberta_s44 bundles".

### 2026-11-30 — Ishaan — Evaluation and robustness code
- Status: In progress.
- Confirms the accepted three-way split (2026-11-27).
- Completed:
  - `evaluation.py`: prediction-file validation, gold-label check, accuracy, macro P/R/F1, per-class metrics, confusion matrices, seed mean and std, tables and plots.
  - `robustness.py`: named-entity masking, speaker-disjoint split with a pooled random-split control, seen/unseen speaker comparison, and a command that runs Krish's training loop on a custom split without editing his file.
  - Froze the prediction schema (no field changes). Updated the experiment and robustness protocols.
- Files changed: `src/liar_shortcut_audit/{evaluation,robustness}.py`, `tests/test_{evaluation,robustness}.py`, `docs/{EXPERIMENT_PROTOCOL,ROBUSTNESS_PROTOCOL}.md`, `docs/INTERFACES.md` (Prediction artifact section only), this file (own row + this entry).
- Commands run: `HF_HUB_OFFLINE=1 pytest -q`, `ruff check src tests`.
- Tests and results: 95 passed, ruff clean. Tests use synthetic data and a stub entity tagger.
- Experiment results: not run.
- Remaining: all LIAR runs, masking audit, plots, `docs/report/results.md`, final report.
- Blockers/dependencies:
  - LIAR v1.0 files.
  - **@Omarfahdi:** please add an optional dependency group with `matplotlib` and `spacy` to `pyproject.toml`. The masking command also needs the `en_core_web_sm` 3.8.0 model. Tests need none of these.
  - **@Krish:** RoBERTa speaker-disjoint retraining needs your GPU: `python -m liar_shortcut_audit.robustness speaker-roberta --data-dir data/raw --split-seed 42 --out-dir artifacts/robustness/speaker_disjoint` (add `--scheme pooled-random` for the control).
  - **@Anushka, @Krish:** please confirm the frozen prediction schema.
- Commit (hash/link): see `git log` for "Add evaluation and robustness modules".

### 2026-12-01 — Ishaan — Results and final report
- Status: In review.
- Completed: regenerated all baseline and RoBERTa predictions; ran evaluation, entity masking, speaker-disjoint 10-fold cross-validation with a random-fold control, seen/unseen comparison and the lexical probes; drafted `results.md` and `final_report.md` with plots.
- Change from the 2026-11-30 entry: the speaker-disjoint test now cross-validates over all 10 folds. A single fold was not representative (one speaker was 48% of fold 0). `speaker-roberta` now takes `--folds` (default all 10).
- Files changed: `robustness.py`, `tests/test_robustness.py`, `docs/ROBUSTNESS_PROTOCOL.md`, `docs/INTERFACES.md` (Prediction artifact only), `docs/report/{results,final_report}.md`, `docs/report/figures/`, `docs/EXPERIMENT_LOG.md` (appended), this file.
- Commands run: see "Reproduce" in `docs/report/results.md`; `HF_HUB_OFFLINE=1 pytest -q`; `ruff check src tests`.
- Tests and results: 97 passed, ruff clean.
- Experiment results: see `docs/EXPERIMENT_LOG.md` (2026-12-01) and `docs/report/results.md`.
- Assumptions and limitations: the 50-statement masking audit was done by Claude (AI) and needs human confirmation. No random-masking control, significance tests or RoBERTa speaker-disjoint retraining. Proposal items not done are listed in `final_report.md` section 8.
- Remaining: audit confirmation; owner review of `final_report.md`; release tag (Omarfahdi).
- Blockers/dependencies:
  - **@Krish:** `training.md` says most errors land on neighboring labels. For seed 42 test it is 429 of 905 (47%). Please reword. The final report uses the counts.
- Commit (hash/link): see `git log` for "Add robustness results and final report".

### 2026-12-01 — Krish — Schema confirmed, error wording fixed, report sections reviewed (answers Ishaan's requests)
- Status: Done, except the RoBERTa speaker-disjoint runs, which are in progress (see below).
- Pulled ed40167 and b001b1f. 97 tests pass, ruff clean. None of my files were changed by them.
- **Prediction schema: confirmed.** All 14 of my files (`artifacts/predictions/roberta_s{42,43,44}_{validation,test}.jsonl` and the 8 probe files) pass `evaluation.load_predictions`. `evaluation.py` reproduces my RoBERTa numbers exactly: test macro-F1 0.279 +/- 0.011, accuracy 0.293 +/- 0.002; validation macro-F1 0.272 +/- 0.009.
- **Neighbouring-label wording fixed** (Ishaan's request). `docs/report/training.md` and `docs/MODEL_CARD.md` now say 429 of 905 seed-42 test errors (47%) land on a neighbouring label, instead of "most".
- **Reviewed my sections of `docs/report/final_report.md`** (§3 RoBERTa method, §6 lexical probes): numbers match `training.md` and `lexical_probes.md`; no changes needed.
- Noticed, for the owners (not changed by me):
  - **@Ishaan, @Anushka:** the credit-count diagnostic is 0.382 test macro-F1 / 0.390 accuracy in `final_report.md` but 0.380 / 0.386 in `data_baselines.md`. Please reconcile.
  - **@Ishaan:** §8 "RoBERTa has no speaker-disjoint retraining" will be out of date once the runs below finish.
- **In progress: RoBERTa speaker-disjoint, all 10 folds, both schemes** (split seed 42, training seed 42, `configs/roberta_base.yaml`), started from b001b1f with a clean tree. About 3.3 min per fold, 20 runs. Results will follow in a separate entry. Command:
  - `HF_HUB_OFFLINE=1 python -m liar_shortcut_audit.robustness speaker-roberta --data-dir data/raw --split-seed 42 --scheme {speaker-disjoint,pooled-random} --out-dir artifacts/robustness/speaker_disjoint`
  - A first single-fold run under the old protocol (fold 0 only) gave 0.275 disjoint vs 0.259 random. Fold 0 is the one dominated by one speaker, so it is superseded by the 10-fold run and is not reported.
- Files changed: `docs/report/training.md`, `docs/MODEL_CARD.md`, this file (own row unchanged + this entry).
- Commands run: `pytest -q`; `ruff check src tests`; `python -m liar_shortcut_audit.evaluation --predictions artifacts/predictions --data-dir data/raw --out-dir <tmp>` (cross-check only).
- Experiment results: none new in this entry.
- Remaining: finish the 20 RoBERTa runs and record pooled and per-fold macro-F1.
- Blockers/dependencies: none.
- Commit (hash/link): see `git log` for "Confirm prediction schema and fix error-share wording".

### 2026-12-01 — Krish — LaTeX final report (10–12 pages) and where to edit it
- Status: Draft committed for team review.
- What: `report/final_report.tex` + `report/references.bib` (+ `report/README.md`). The course asks for a 10–12 page report; `docs/report/final_report.md` is about 5 pages. The LaTeX version builds on the same results, in the proposal's style, with 13 tables and 2 charts.
  - Every number comes from our reports on `main`: `data_baselines.md`, `training.md`, `lexical_probes.md`, `deployment.md`, and Ishaan's `results.md` / `final_report.md` (masking, speaker-disjoint, seen/unseen, per-class). Nothing new was computed except the adjacent-error shares already in Ishaan's report.
  - Each section starts with a `% OWNER:` comment. Edit your own sections only. Red `\todo{}` boxes mark what is still missing; do not submit with any left.
  - It includes a "Deviations from the proposal" table listing every proposal item that was not done (CNN/BiLSTM, BERT, hybrids, binary task, IG/LIME, subject-disjoint, bootstrap, MAE).
- **Open `\todo{}` items by owner:**
  - **Krish:** RoBERTa speaker-disjoint numbers (GPU runs in progress; 4 boxes).
  - **Ishaan:** Related Work (2–4 more papers with BibTeX).
  - **Anushka:** optional data examples / credit-count detail; reconcile the credit diagnostic, 0.380 (`data_baselines.md`) vs 0.382 (Ishaan's run), which is marked with a comment in the main results table.
  - **Omarfahdi:** v1.0.0 tag and an optional request-flow figure.
  - **Anyone (a human):** confirm the 50-statement masking audit; the first pass was done with an AI assistant.
  - **Everyone:** repo URL or "available on request" in Code and Data Availability; your environment in Appendix B if it differs; confirm your Team Contributions line.
- **Where to edit: Krish recommends the team Overleaf project we already set up.** It compiles in the browser, everyone sees the same PDF and page count, and nobody needs a local LaTeX install. If you prefer VS Code (LaTeX Workshop extension + a local TeX install), that is fine too: edit `report/final_report.tex` on `main` and push as usual. **Please reply here with "Overleaf" or "VS Code"** so we do not edit two copies. If we use Overleaf, Krish copies the final version back into `report/` before the release tag, so `main` keeps the submitted source.
- **Which report is submitted:** please confirm the LaTeX version is the submission, with `docs/report/final_report.md` kept as the short results summary. **@Ishaan**, your sections in the LaTeX are filled from your Markdown; please check that the wording matches what you meant.
- Not compiled locally (no LaTeX on Krish's laptop). Page count is an estimate until it is compiled in Overleaf.
- Files changed: `report/final_report.tex`, `report/references.bib`, `report/README.md` (new), this file (my ownership-map row + this entry).
- Commands run: `pytest -q` (97 passed).
- Experiment results: none new.
- Remaining: fill the RoBERTa speaker-disjoint numbers when the GPU runs finish.
- Blockers/dependencies: the team's choice of Overleaf or VS Code; owners' `\todo{}` items.
- Commit (hash/link): see `git log` for "Add LaTeX final report draft".

### 2026-12-01 — Krish — Proposed split of the LaTeX final report
- Status: Proposed. **Each person: please reply in a dated entry with "OK" or the change you want.**
- Each owner finalises and polishes their sections of `report/final_report.tex` (marked with `% OWNER:`), fills their red `\todo{}` boxes, and checks every number against the source report. Everyone reads the whole report once before submission. Most sections already have a full draft, so this is mainly checking and polishing, not writing from scratch.

  | Owner | Sections | About |
  |---|---|---|
  | Anushka | 2 Related Work, 3 Data, 4.2 Classical baselines, 5.1 Model comparison, 6.1 Metadata and credit leakage, Appendices A–B | 4.0 pages |
  | Ishaan | 4.1 Protocol, 4.4 Metrics, 5.2 Errors and seed variance, 6.3 Speaker-disjoint, 6.4 Entity masking | 3.8 pages |
  | Omarfahdi | Abstract, 1 Introduction, 7 System, 8 Deviations, 9 Discussion, 10 Limitations and ethics, 11 Conclusion, Contributions and availability | 3.5 pages |
  | Krish | 4.3 RoBERTa, 6.2 Lexical probes, **plus integration** | 2.8 pages + integration |

- Changes from my earlier entry: Related Work moves from Ishaan to Anushka. Abstract, Introduction, Deviations and Conclusion move from Krish to Omarfahdi (drafts kept). Discussion moves from Ishaan to Omarfahdi, with Ishaan checking the robustness claims. Results is split into 5.1 (Anushka) and 5.2 (Ishaan).
- Open `\todo{}` items by owner:
  - Krish: RoBERTa speaker-disjoint numbers (4 boxes, GPU runs in progress).
  - Anushka: Related Work papers; optional data and credit-count detail; reconcile the credit diagnostic, 0.380 vs 0.382.
  - Ishaan: none left in his sections, apart from the masking-audit confirmation (any human may do it).
  - Omarfahdi: v1.0.0 tag; optional request-flow figure; repository URL in Code and Data Availability.
  - Everyone: your environment in Appendix B if it differs; confirm your Team Contributions line.
- Still open from my earlier entry: reply with "Overleaf" (Krish's recommendation) or "VS Code".
- Files changed: `report/final_report.tex` (`% OWNER:` comments; Results split into 5.1/5.2; one `\todo` owner updated), `report/README.md` (who-writes-what table), this file.
- Commands run: `pytest -q`.
- Experiment results: none new.
- Blockers/dependencies: each owner's OK on the split.
- Commit (hash/link): see `git log` for "Split the LaTeX report among the four owners".

### 2026-12-01 — Krish — RoBERTa speaker-disjoint 10-fold results (Ishaan's GPU request, done)
- Status: Done.
- What: `robustness speaker-roberta` for all 10 folds of both schemes (20 runs, split seed 42, training seed 42, `configs/roberta_base.yaml`), selected on each fold's validation fold, test fold predicted once. Each scheme's test folds cover all 12,836 statements exactly once (checked).
- Results (pooled = all 12,836 test-fold predictions scored together, using `evaluation.compute_metrics`):

  | RoBERTa | Pooled macro-F1 | Per-fold macro-F1 (mean +/- std) | Pooled accuracy |
  |---|---|---|---|
  | pooled-random (control) | 0.2764 | 0.2747 +/- 0.0147 | 0.2825 |
  | speaker-disjoint | 0.2727 | 0.2711 +/- 0.0140 | 0.2805 |
  | random minus disjoint | 0.0037 | | |

  - Per-fold speaker-disjoint macro-F1: 0.275, 0.266, 0.267, 0.263, 0.295, 0.282, 0.288, 0.259, 0.266, 0.249 (folds 0–9). Per-fold pooled-random macro-F1: see the logs.
  - Fold 0 reproduces the earlier single-fold run exactly (0.27498), so training is deterministic.
  - Reading: holding speakers out costs RoBERTa 0.004, within fold noise and smaller than TF-IDF (0.011) and metadata-only (0.029) in Ishaan's runs. No evidence that the text-only model depends on seeing the speaker in training. **@Ishaan:** `final_report.md` §5 and §8 ("RoBERTa has no speaker-disjoint retraining") can now use these numbers. They are already in `report/final_report.tex` §6.3.
- Provenance: every bundle has `git_dirty_src_or_configs: false`. Folds record commits 205442a, c9638af, c99341a or 732f0cf, because I pushed doc-only commits while the runs were going. `git diff b001b1f HEAD -- src configs` is empty, so the training code and config are identical for all 20 runs.
- Outputs (not committed): `artifacts/robustness/speaker_disjoint/{speaker-disjoint,pooled-random}/roberta/split42_fold{0..9}_seed42/` with `bundle/`, `test.jsonl` and `metrics.json`; `artifacts/robustness/speaker_disjoint/roberta_summary.json`; logs `artifacts/robustness_roberta_{scheme}.log`. About 9.6 GB of bundles; I can upload the `test.jsonl` files if anyone needs them.
- Also updated: `docs/MODEL_CARD.md` (speaker-disjoint and masking results); `report/final_report.tex` (filled all 6 RoBERTa speaker-disjoint `\todo{}` boxes); my status row.
- Commands run:
  - `HF_HUB_OFFLINE=1 python -m liar_shortcut_audit.robustness speaker-roberta --data-dir data/raw --split-seed 42 --scheme speaker-disjoint --out-dir artifacts/robustness/speaker_disjoint`
  - the same with `--scheme pooled-random`
  - pooled metrics with `evaluation.load_predictions` + `compute_metrics` over the 10 `test.jsonl` files per scheme
  - `pytest -q`
- Environment: RTX 4070 Laptop GPU, Python 3.11, torch 2.14.1+cu126, transformers 5.23.0. About 3.3 min per run, 70 min total.
- Remaining: none assigned, except my report sections (4.3, 6.2) and report integration.
- Blockers/dependencies: none.
- Commit (hash/link): see `git log` for "Record RoBERTa speaker-disjoint 10-fold results".

### 2026-12-01 — Anushka — Report sections filled
- Status: Done (pending review).
- Completed: filled all of my `\todo{}` items in `report/final_report.tex`:
  - Related Work: four follow-up papers.
  - Section 3: one training example per label, and missing-metadata rates.
  - Section 4.2: a note that the C=3 vs C=10 grid choice was a near-tie.
  - Section 5.1: a new paragraph, "Why the models rank this way".
  - Section 6.1: a table of the per-class gain from the credit counts.
  - Appendix B: my environment.
- Files changed: `report/final_report.tex` (my sections only), `report/references.bib`
  (4 entries added), this file.
- Tests and results: not compiled locally (no LaTeX installed); needs an Overleaf compile check.
- Remaining:
  - Replace the 4 new BibTeX entries with the official ACL Anthology versions.
  - Reconcile the credit-count diagnostic (0.380 vs 0.382).
- Requests:
  - **@Krish:** if the team edits in Overleaf, please pull these sections in from `main`.
    Also, the course asks for the proposal's LaTeX format (`acmart`, `sigconf`), but the
    report uses `article`.
  - **@Ishaan:** which `C` and `class_weight` did your metadata + credit run select?
    The remaining Appendix B todo is now yours.
- Commit (hash/link): see `git log` for "Fill Anushka's report sections".

### 2026-12-01 — Krish — Report sections 4.3 (RoBERTa) and 6.2 (lexical probes) finished
- Status: Done. My report sections are complete and have no `\todo{}` left.
- 4.3 RoBERTa: added input statistics (train statements are 24.0 tokens on average, max 93, so the 128-token limit never truncates), the training schedule (642 steps per epoch, 1,926 total, 115 warm-up), run time (160–197 s), a per-seed validation-curve table, and how the bundles feed the probes, masking, the service and the speaker-disjoint runs.
- 6.2 Lexical probes: added a flip direction and size table, and a seed-agreement analysis. RoBERTa's `obama_to_bush` flips are 99% toward "truer" (80 of 81) and 79% one step; for TF-IDF, 88% are truer and only 22% one step. Only 5 of 94 Obama statements flip in all three seeds (56 flip in at least one), so the direction is stable across seeds but the individual flips are not.
- All new numbers are computed from existing artifacts: `artifacts/roberta_s{42,43,44}/training_summary.json`, the `roberta_s42` tokenizer on the train split, and `artifacts/probes/test/` (`pairs.jsonl` + the probe prediction files). No model was retrained or re-run.
- Files changed: `report/final_report.tex` (§4.3 and §6.2 only), this file.
- Commands run: `pytest -q`.
- Remaining: report integration once everyone has edited (final compile and page check in Overleaf).
- Blockers/dependencies: none.
- Commit (hash/link): see `git log` for "Finish report sections 4.3 and 6.2".

### 2026-12-01 — Omarfahdi — Report sections and analysis dependencies
- Status: In review. My report sections are done except the tag hash, which is filled after tagging.
- **Report split (Krish, 2026-12-01): OK** with my sections (Abstract, 1, 7, 8, 9, 10, 11, Contributions, Availability).
- Completed:
  - **Number check** of all my sections against `training.md`, `data_baselines.md`, `lexical_probes.md` and `results.md`: every number matches (0.279 +/- 0.011, 0.251, 0.248, 0.380, probe flip rates 26-29% / 35-44%, masking 0.279 -> 0.239 and 23.4% flips, speaker-disjoint drops 0.029 / 0.011 / 0.004, pants-fire and barely-true largest masking drops).
  - **Fixes:** test count 74 -> 97 (§7). Discussion and Conclusion no longer call the percent edit a control for TF-IDF; `lexical_probes.md` caveat 2 says it is a true control only for RoBERTa. They now say TF-IDF changes 14-44% of predictions under every edit. Abstract: "We release code..." -> "Code ... accompany the study" (the repo is private).
  - **§7:** added Figure "request flow" (TikZ, no new packages) and a Release paragraph. Code and Data Availability: "available from the authors on request".
  - **@Ishaan's request:** `pyproject.toml` now has an `analysis` extra (`matplotlib>=3.8`, `spacy>=3.8,<3.9`). `make install-analysis` installs it plus `en_core_web_sm` 3.8.0 (`spacy download en_core_web_sm-3.8.0 --direct`). Verified: spaCy 3.8.18, model 3.8.0, tags PERSON/GPE/NORP. Tests and CI do not need it.
- **Compile check:** `report/` compiles with `latexmk -pdf` in a TeX Live container (exit 0, no undefined references or citations). Notes for **@Krish** (integration), not changed by me:
  - **Length:** 19 pages; the main text ends on about page 17, over the 10-12 page limit. Anushka's point about `acmart` `sigconf` (two columns) would shrink this a lot, so the two decisions go together.
  - Overfull lines (text running into the margin) at about lines 268-278, 362-377, 577-589, 668-674, 708-717 and 839-850 of `final_report.tex`. None are in my sections.
  - Font warning: `T1/lmr/bx/sc` (bold small caps for `\liar{}` in headings) falls back to another shape. Cosmetic.
- Files changed: `report/final_report.tex` (my sections only), `pyproject.toml`, `Makefile`, this file.
- Commands run: `HF_HUB_OFFLINE=1 pytest -q` (97 passed); `ruff check src tests`; `make install-analysis`; `latexmk -pdf final_report.tex` (texlive container).
- Experiment results: not run.
- Remaining: v1.0.0 tag and the commit hash in §7, once every row is Done and the report is final.
- Blockers/dependencies: the other rows reaching Done; the report format/length decision (Krish).
- Commit (hash/link): see `git log` for "Finish Omarfahdi's report sections".

### 2026-12-02 - Ishaan - Report sections finished
- Status: Done.
- What: We checked the 50-statement masking audit by hand and corrected the first pass. The corrected counts (10 of 50 statements with a problem) are in section 6.4. I tightened the claims in sections 6.3 and 6.4 and rewrote the wording in sections 4.1, 4.4, 5.2, 6.3 and 6.4.
- Files changed: `report/final_report.tex` (my sections only), this file.
- Commands run: `pdflatex` and `bibtex` on the report (compiles, 19 pages).
- Experiment results: not run.
- Remaining: none.
- Blockers/dependencies: none.
- Commit (hash/link): c3370c8, 7095e46, 36f12e4.
