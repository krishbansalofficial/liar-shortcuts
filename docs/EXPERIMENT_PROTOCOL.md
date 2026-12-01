# Experiment protocol

## Primary task
Six-way LIAR classification. Freeze the label order in labels.py before training. Binary grouping is optional stretch work only.

## Splits
Primary evaluation uses official train/validation/test. Train on train; select hyperparameters/checkpoints on validation; evaluate test only after selection.
Speaker-disjoint evaluation is a separate grouped stress test. No speaker may cross partitions. Document missing-speaker handling and class balance; do not conflate with official benchmark.

## Model variants
1. TF-IDF unigram/bigram + Logistic Regression (required).
2. LinearSVC (optional).
3. RoBERTa-base fine-tuned on statement text only (required).
4. Metadata-only Logistic Regression (required diagnostic).
Keep transformer text-only in this two-week scope to isolate text vs metadata signals.

## Metrics
Primary: macro-F1. Also accuracy, macro precision/recall, per-class precision/recall/F1, confusion matrix. Optional ordinal metrics only with explicit justification of ordinal assumptions.

`evaluation.py` is the authoritative implementation. Macro averages cover all six labels, and a class that is never predicted scores 0. Seed results are reported as mean and sample standard deviation (ddof=1).

## Shortcut probes
- Metadata-only: predictive metadata signal does not by itself prove text model causally relies on it.
- Entity masking: fixed documented procedure; manually audit a sample; masking can remove meaningful content.
- Speaker-disjoint: report separately; distribution and class balance change.
- Lexical probes: version-control original/edited examples and rationale; flip rate is diagnostic, not guaranteed semantic counterfactual evidence.

## Reproducibility
Record git commit, dataset source/version, split, model/tokenizer, seed, hyperparameters, hardware/runtime, checkpoint criterion, metrics and artifact paths. Prefer three seeds if feasible; disclose single-seed limitations. Never tune on test.

## Interpretation
LIAR labels are historical PolitiFact ratings, not universal ground truth. Dataset is small, short-text, political and time-bounded. High in-distribution performance does not establish real-world misinformation detection. Avoid causal claims without isolating the mechanism. Do not deploy as an automated truth arbiter.
