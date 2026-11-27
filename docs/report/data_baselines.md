# Data and classical baselines

Owner: Anushka. Draft section for the final report (2026-11-27).

## Data
We use the original LIAR v1.0 author release (Wang, 2017) with its official split:

| Split | Statements |
|---|---|
| train | 10,269 |
| validation | 1,284 |
| test | 1,283 |

The files match the published counts and our recorded SHA-256 hashes. No statement ID
appears in more than one split. Nine statement texts recur between train and an evaluation
split, mostly short "On X." items, and we keep them to preserve the official split.

Two properties of the data matter for the shortcut question:

1. **Speakers repeat across splits.** 84% of test statements (1,083 of 1,283) come from a
   speaker who also appears in train. A model can therefore benefit from speaker identity
   on the official split. This is why the speaker-disjoint stress test is needed.
2. **The credit-history counts leak labels.** The five counts are speaker-level totals that
   include the current statement's label. They also include labels of the speaker's
   statements in the other splits.
   - We subtract each row's own label, as Wang (2017) recommends. For 34 rows the relevant
     count was already zero, so the counts don't always include the current statement.
   - Subtracting the own label cannot remove the cross-split leakage.
   - We therefore exclude the counts from the metadata-only baseline and report a separate
     leakage diagnostic that uses them.

Full details are in `docs/DATA_DICTIONARY.md`.

## Classical baselines
All models are trained on train only.
- **Model selection:** hyperparameters are chosen by validation macro-F1, then test is
  predicted once.
- **Search grid:** inverse regularization C ∈ {0.01, 0.03, 0.1, 0.3, 1, 3, 10} × class
  weighting ∈ {none, balanced}.
- **Seed and software:** seed 42, scikit-learn 1.9.1.
- **Determinism:** re-running produced byte-identical prediction files.

| Model | Inputs | Selected | Val macro-F1 | Test macro-F1 | Test acc. |
|---|---|---|---|---|---|
| Majority (class prior) | none | — | 0.054 | 0.057 | 0.208 |
| TF-IDF + LogReg | statement | C=3, balanced | 0.266 | **0.251** | 0.251 |
| TF-IDF + LinearSVC (calibrated) | statement | C=0.3 | 0.243 | 0.219 | 0.246 |
| Metadata-only LogReg | speaker, party, state, job, subject, context | C=0.03 | 0.274 | **0.248** | 0.255 |
| Metadata + credit counts (leakage diagnostic) | above + adjusted credit counts | C=10, balanced | 0.384 | 0.380 | 0.386 |

How the TF-IDF features are built:
- unigrams and bigrams;
- `min_df` = 2;
- sublinear TF;
- lowercased text.

Ishaan's evaluation module will produce the authoritative metrics, including per-class
results and confusion matrices, from the saved prediction files.

## What this does and does not show
- **Text-only TF-IDF is barely above chance.** It reaches 0.251 test macro-F1, close to
  the ~27% accuracy of the original text-only CNN.
  - Its errors are spread across all classes. Only 44% of test errors (422 of 961) go to
    an adjacent label.
  - Its most predictive n-grams for `pants-fire` include names and topics such as
    "obama", "obamas", "muslim", "socialists" and "border". These are candidate shortcut
    cues for the lexical probes and the entity masking.
- **Metadata alone matches the text model.** Who said something, and where, predicts the
  label as well as what was said (0.248 vs 0.251 test macro-F1).
  - The strongest metadata features for `pants-fire` are speakers such as `chain-email`,
    `blog-posting` and `donald-trump`, and the `party=none` category.
  - This does not show that the text model *uses* speaker information. It shows that such
    information is available as a shortcut.
- **Credit counts raise macro-F1 to 0.380.** This mostly reflects leakage of label totals,
  not legitimate signal. Results that use these counts must not be compared with
  text-only models as if they were metadata.
- **Limitations:**
  - Results use a single seed. The deterministic linear models don't vary across seeds;
    only LinearSVC's calibration split could.
  - Statements are short.
  - LIAR labels are historical PolitiFact ratings, not ground truth.

## Reproduce
```bash
python -m liar_shortcut_audit.data --data-dir data/raw
python -m liar_shortcut_audit.baselines --config configs/baseline_default.yaml
```
Outputs go to `artifacts/baselines/<model>/seed42/`, which is not committed:
- `predictions_{validation,test}.jsonl`
- `metrics.json`
- `run_summary_seed42.json` in `artifacts/baselines/`

The full run takes about 5.5 minutes on a laptop CPU.
