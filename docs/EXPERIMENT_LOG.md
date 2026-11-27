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
