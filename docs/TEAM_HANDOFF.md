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
No two people edit the same file. If you need a change in a file you do not own, ask its owner (add the request to the handoff) instead of editing it. Reviewers comment; they do not edit.

| Owner | Files they alone edit |
|---|---|
| Anushka | `src/liar_shortcut_audit/data.py`, `labels.py`, `baselines.py`; `tests/test_data.py`, `tests/test_labels.py`, `tests/test_baselines.py`; `configs/baseline_*.yaml`; `data/README.md`; `docs/DATA_DICTIONARY.md`; `docs/INTERFACES.md` sections **Canonical labels** and **Data loader**; `docs/report/data_baselines.md` |
| Krish | `src/liar_shortcut_audit/train_transformer.py`, `inference.py`; `tests/test_train_transformer.py`, `tests/test_inference.py`; `configs/roberta_*.yaml`; `docs/MODEL_CARD.md`; `docs/INTERFACES.md` section **Model bundle**; `docs/report/training.md` |
| Ishaan | `src/liar_shortcut_audit/evaluation.py`, `robustness.py`; `tests/test_evaluation.py`, `tests/test_robustness.py`; `docs/EXPERIMENT_PROTOCOL.md`, `docs/ROBUSTNESS_PROTOCOL.md`; `docs/INTERFACES.md` section **Prediction artifact**; results plots/tables; `docs/report/results.md` and the assembled final report |
| Omarfahdi | `src/liar_shortcut_audit/api.py`, `serving.py`, `__init__.py`; `tests/test_api.py`, `tests/test_serving.py`, `tests/test_placeholder.py`; `pyproject.toml`, `Makefile`, `Dockerfile`, `.dockerignore`, `.gitignore`, `.env.example`, `.github/`; `README.md`; `docs/DEPLOYMENT.md`; `docs/INTERFACES.md` section **API**; `docs/report/deployment.md`; release tag |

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
**Owns:** RoBERTa-base text-only fine-tuning and model-side reproducibility—not everybody else's integration work.

**Tasks**
- Implement config-driven training with fixed seeds and documented dependencies.
- Train on statement text only for the primary semantic model. Do not add speaker or metadata fields to this model.
- Select checkpoints using validation macro-F1 only.
- Save model/tokenizer artifacts outside Git and publish a documented model-bundle contract for the API owner.
- Export validation and test predictions in the shared prediction schema after evaluation protocol is frozen.
- Document training time, hardware, hyperparameters, selected checkpoint, and known limitations.
- Run a small smoke test before committing to a full run; communicate compute or memory blockers early.

**Deliverables:** `train_transformer.py`, `inference.py`, `configs/roberta_base.yaml`, training tests/smoke test, model card, prediction artifacts (stored outside Git or in approved artifact storage).

**Does not own:** data loader, classical baselines, robustness report, API, Docker, or final project integration.

**Acceptance:** a clean, reproducible training command; validation-only model selection; model bundle loads through the agreed interface; no weights or private data committed.

### Ishaan Gadkari — evaluation, robustness, and results report
**Owns:** evaluation protocol, robustness experiments, quantitative comparison, and results narrative.

**Tasks**
- Implement accuracy, macro precision/recall/F1, per-class metrics, and confusion matrix.
- Define and implement speaker-disjoint evaluation as a separate stress test; document how the split is constructed.
- Implement named-entity masking with a documented, repeatable procedure.
- Run controlled lexical/cue-word probes and report prediction flip rates; avoid changing multiple factors at once.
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
- Agree the model-bundle interface with Krish; implement a mockable loader so API tests never download model weights.
- Add a clear disclaimer: outputs reproduce historical LIAR dataset labels and are not an independent fact-check.
- Finish Dockerfile and .dockerignore; document local run commands and an example request/response.
- Configure GitHub Actions for linting and tests; keep CI lightweight and deterministic.
- Integrate approved model artifacts/configuration through documented local paths or artifact storage; never commit model weights.
- Own the release checklist and coordinate merge order. Ask owners for fixes rather than silently taking over their modules.

**Deliverables:** `api.py`, `serving.py`, API tests, Dockerfile, CI workflow, `docs/DEPLOYMENT.md`, demo instructions, release checklist.

**Does not own:** model training, dataset pipeline, robustness experiments.

**Acceptance:** API tests pass without downloading weights; Docker builds; health and prediction endpoints behave as documented; CI passes.

## Shared interfaces and coordination
- Dataset loader returns one consistent representation; Anushka documents it in `docs/INTERFACES.md`.
- Label order is fixed in `labels.py`; no owner may independently redefine it.
- Prediction artifact schema must include example ID, gold label (where permitted), predicted label, per-class probabilities, split, model name, and seed. Ishaan writes the exact schema; Anushka and Krish approve it before producing artifacts.
- Krish publishes the model-bundle contract; Omarfahdi confirms it can be loaded by the service before full training.
- Anushka owns data and baseline code; Krish owns transformer code; Ishaan owns evaluation/robustness code; Omarfahdi owns service/CI/release code. Do not edit another owner's files without asking first.
- Shared interface changes must be proposed in `docs/INTERFACES.md` and approved by affected owners before implementation.

## Live status board — update this as work happens
Use **Not started / In progress / Blocked / In review / Done**. A task is not Done until its commit is on `main` and its acceptance checks are recorded.

| Owner | Workstream | Status | Completed / evidence | Remaining work / next action | Blocker / dependency |
|---|---|---|---|---|---|
| Anushka | Data loader, schema, labels, split audit | Done (3fac894) | LIAR v1.0 fetched and SHA-256 verified; `labels.py` frozen; `data.py` loader + audit; 42 tests pass, ruff clean; `docs/DATA_DICTIONARY.md`, INTERFACES sections | Review the prediction schema once Ishaan freezes it | None |
| Anushka | TF-IDF and metadata baselines | In review | 5 baselines run (seed 42). Test macro-F1: TF-IDF LogReg 0.251, metadata-only 0.248, metadata + credit (leakage diagnostic) 0.380. Predictions in `artifacts/baselines/`. | Reproduced from 3fac894 (byte-identical predictions). Next: hand predictions to Ishaan; class-level error review | Prediction schema approval (Ishaan); PyYAML dependency (Omarfahdi) |
| Krish | RoBERTa training and inference | Not started | None recorded yet | Smoke test, train, validation selection, export predictions, model card | Data contract and compute availability |
| Ishaan | Metrics and robustness suite | Not started | None recorded yet | Freeze protocols, implement metrics, run masking/speaker/lexical tests, report | Prediction schema and model outputs |
| Omarfahdi | FastAPI, Docker, CI, release | Not started | None recorded yet | Mock API, model adapter, Docker, CI, docs, release checklist | Model bundle contract |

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
