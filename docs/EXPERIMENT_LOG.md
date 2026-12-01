# Experiment log

Append one section per run. Never overwrite previous runs.

Template:
- Date/time and owner
- Git commit
- Dataset source/version and split
- Model and seed
- Config and hardware
- Checkpoint selection criterion
- Metrics and artifact paths
- Notes, failures and interpretation caveats


## 2026-11-27 — Anushka — Classical baselines, run 1
- Git commit: 4bbcf5f plus uncommitted changes to src/ and configs/. Will be re-run from the
  committed code.
- Dataset: LIAR v1.0 author release, all three file SHA-256 hashes verified. Official
  split: fit on train, select on validation, predict test once.
- Models: majority, tfidf_logreg, tfidf_linearsvc, metadata_logreg, metadata_credit_logreg.
  Seed 42.
- Config: `configs/baseline_default.yaml`. Grid: C in {0.01, 0.03, 0.1, 0.3, 1, 3, 10} x
  class_weight in {None, balanced}.
- Hardware and software: Windows 11 laptop CPU, Python 3.14.10, scikit-learn 1.9.1,
  pandas 3.1.1. About 5.5 minutes in total.
- Selection criterion: validation macro-F1. Test was never used for selection.
- Metrics (test macro-F1 / test accuracy):

  | Model | Test macro-F1 | Test accuracy |
  |---|---|---|
  | majority | 0.057 | 0.208 |
  | tfidf_logreg | 0.251 | 0.251 |
  | tfidf_linearsvc | 0.219 | 0.246 |
  | metadata_logreg | 0.248 | 0.255 |
  | metadata_credit_logreg (leakage diagnostic) | 0.380 | 0.386 |

- Artifacts (not committed): `artifacts/baselines/<model>/seed42/predictions_{validation,test}.jsonl`,
  `metrics.json`, `artifacts/baselines/run_summary_seed42.json`, `artifacts/data_audit.json`.
- Caveats:
  - Single seed.
  - metadata_credit_logreg uses speaker credit counts that include labels from every
    split, so it measures leakage, not harmless metadata.
  - Ishaan's evaluation module will produce the authoritative metrics.

## 2026-11-27 — Anushka — Classical baselines, run 2 (reproduction from the committed code)
- Git commit: 3fac894. The run recorded 1a9f5b1, which has an identical tree and was
  replaced by 3fac894 when only its commit message was rewritten.
- The run reported a "dirty" source tree. That was a false positive from an untracked
  `egg-info` folder; the check now ignores untracked files.
- Same data, config, seed and hardware as run 1.
- Result: all 10 prediction files (5 models × validation/test) are **byte-identical** to
  run 1, so the metrics are unchanged.
  - tfidf_logreg: 0.251 test macro-F1.
  - metadata_logreg: 0.248 test macro-F1.
  - metadata_credit_logreg: 0.380 test macro-F1 (leakage diagnostic).
- Run 1's results are reproducible from the committed code.

## 2026-11-27 — Krish — RoBERTa-base text-only, seed 42, run 1
- Git commit: 932808c plus uncommitted changes to my files. Will be re-run from the committed code.
- Dataset: LIAR v1.0 author release (zip SHA-256 matches `data/README.md`). Official split: train on train, select on validation. Test not used.
- Model: `roberta-base`, statement text only, seed 42.
- Config: `configs/roberta_base.yaml`. lr 2e-5, weight decay 0.01, warmup 6%, 3 epochs, batch 16, max_length 128, fp16.
- Hardware and software: RTX 4070 Laptop GPU (8 GB), Windows 11, Python 3.11, torch 2.14.1+cu126, transformers 5.23.0. Training took 190 s.
- Selection criterion: validation macro-F1. Epoch 3 was selected.
- Validation metrics: epoch 1 macro-F1 0.196 / acc 0.241; epoch 2 0.243 / 0.262; **epoch 3 0.281 / 0.287**.
- Artifacts (not committed): `artifacts/roberta_s42/` (bundle), `artifacts/predictions/roberta_s42_validation.jsonl`, `artifacts/roberta_s42_train.log`.
- Caveats: single seed; validation only; an earlier identical attempt stopped silently after epoch 2 (cause unknown). The re-run reproduced epochs 1–2 exactly.

## 2026-11-27 — Krish — RoBERTa seeds 43 and 44, test evaluation, lexical probes
- Git commit: 932808c plus uncommitted changes to my files (`git_dirty_src_or_configs: true` in the seed 43 and 44 bundles). Same data, config and hardware as run 1.
- Seeds 43 and 44 (validation macro-F1 per epoch):
  - Seed 43: epoch 1 0.121, epoch 2 **0.264** (selected), epoch 3 0.257.
  - Seed 44: epoch 1 0.161, epoch 2 0.265, epoch 3 **0.271** (selected).
- Freeze, then test: all three models were selected by validation only, then test predictions were exported once per seed (`inference --allow-test`).

  | Seed | Val macro-F1 | Test macro-F1 | Test accuracy |
  |---|---|---|---|
  | 42 | 0.281 | 0.283 | 0.295 |
  | 43 | 0.264 | 0.267 | 0.292 |
  | 44 | 0.271 | 0.287 | 0.291 |
  | Mean +/- std | 0.272 +/- 0.009 | 0.279 +/- 0.011 | 0.293 +/- 0.002 |

- Lexical probes on official test (`python -m liar_shortcut_audit.probes ...`): see `docs/report/lexical_probes.md` for the full results.
  - RoBERTa / TF-IDF flip rates: obama_to_bush 0.287 / 0.436; party_swap 0.049 / 0.344; percent control 0.051 / 0.272.
  - The TF-IDF model is Anushka's recorded selection (C=3, balanced), refit on train. It reproduces her test macro-F1 of 0.2506.
- Found while checking: re-running Anushka's TF-IDF grid search in this environment (Python 3.11, numpy 2.4.6) selects C=10 instead of C=3. Validation macro-F1 is 0.2669 vs 0.2655, a near-tie that flips across environments; C=10 gives test macro-F1 0.242. Her recorded results stand. The probes use her recorded choice.
- An earlier probe run had an unnatural "Barack Bush" edit. The pattern was fixed and the run repeated. Only the corrected run is reported.
- Artifacts (not committed): `artifacts/roberta_s{42,43,44}/`, `artifacts/predictions/`, `artifacts/probes/test/`, the `*_train.log` files.


## 2026-12-01 — Ishaan — Evaluation and robustness
- Git commit: ed40167 plus uncommitted changes to `robustness.py` and its tests (committed with this entry).
- Data: LIAR v1.0, file SHA-256 hashes verified. Predictions regenerated from the committed baseline code (seed 42) and Krish's three bundles.
- Environment: Linux CPU, Python 3.13, scikit-learn 1.9.1, torch 2.15.0, transformers 5.24.1, spaCy 3.8.18 with en_core_web_sm 3.8.0.
- Official test macro-F1: RoBERTa 0.279 +/- 0.011 (seeds 42, 43, 44), TF-IDF LogReg 0.251, metadata 0.248, LinearSVC 0.219, majority 0.057, metadata + credit (leakage diagnostic) 0.382.
- Entity masking, test, 1,005 of 1,283 changed: RoBERTa 0.279 -> 0.239 (3 seeds), flip rate 0.234; TF-IDF 0.251 -> 0.235, flip rate 0.258.
- 10-fold pooled macro-F1, split seed 42, random vs speaker-disjoint: TF-IDF 0.247 vs 0.236; metadata 0.253 vs 0.224; majority 0.057 vs 0.057. RoBERTa not run.
- Artifacts (not committed): `artifacts/evaluation/`, `artifacts/robustness/`.
- Caveats: no significance tests; no random-masking control; masking audit done by an AI assistant, pending human review. An earlier single-fold speaker run was discarded because one speaker dominated its test fold.
