# RoBERTa text-only training

Owner: Krish. Status: done. Three seeds trained, models frozen by validation macro-F1, test evaluated once (2026-11-27).

## Setup
- Model: `roberta-base`, fine-tuned to classify all six labels. The input is `statement` only, with no speaker or metadata. This isolates the signal in the text itself.
- Data: LIAR v1.0, official split. Trained on train (10,269 rows), selected on validation (1,284 rows).
- Config: `configs/roberta_base.yaml` (lr 2e-5, weight decay 0.01, 6% warmup, 3 epochs, batch 16, max_length 128, fp16, seed 42).
- Selection: the epoch with the highest validation macro-F1.

## Reproduce
```bash
python -m liar_shortcut_audit.train_transformer --config configs/roberta_base.yaml     --data-dir data/raw --output-dir artifacts/roberta_s42
python -m liar_shortcut_audit.inference --bundle artifacts/roberta_s42 --data-dir data/raw     --split validation --out artifacts/predictions/roberta_s42_validation.jsonl
```
The first command takes about 3 minutes on an RTX 4070 Laptop GPU.

## Results (seed 42, validation)
| Epoch | Train loss | Val macro-F1 | Val accuracy |
|---|---|---|---|
| 1 | 1.741 | 0.196 | 0.241 |
| 2 | 1.662 | 0.243 | 0.262 |
| **3 (selected)** | 1.546 | **0.281** | **0.287** |

Per-class validation F1 (selected epoch):

| Label | pants-fire | false | barely-true | half-true | mostly-true | true |
|---|---|---|---|---|---|---|
| F1 | 0.284 | 0.339 | 0.210 | 0.288 | 0.305 | 0.263 |

Validation macro-F1 of Anushka's baselines, for reference: TF-IDF + LogReg 0.266, metadata-only LogReg 0.274.

## Seeds and official test results (models frozen before test was run)
Each seed's checkpoint was selected by validation macro-F1 only.

| Seed | Selected epoch | Val macro-F1 | Val accuracy | Test macro-F1 | Test accuracy |
|---|---|---|---|---|---|
| 42 (primary, chosen in advance) | 3 | 0.281 | 0.287 | 0.283 | 0.295 |
| 43 | 2 | 0.264 | 0.287 | 0.267 | 0.292 |
| 44 | 3 | 0.271 | 0.278 | 0.287 | 0.291 |
| **Mean +/- std** | | **0.272 +/- 0.009** | 0.284 +/- 0.005 | **0.279 +/- 0.011** | 0.293 +/- 0.002 |

Test macro-F1 of Anushka's baselines (seed 42): TF-IDF + LogReg 0.251, metadata-only 0.248. The metadata + credit-count model scores 0.380, but it is a leakage diagnostic, not a fair comparator.

Seed 42 per-class test F1: pants-fire 0.212, false 0.346, barely-true 0.280, half-true 0.271, mostly-true 0.305, true 0.285.

Seed 42 test confusion matrix (rows are gold labels, columns are predictions, both in canonical order):
```
[[14, 29, 14, 13,  9, 13],
 [ 5, 92, 30, 42, 43, 38],
 [ 9, 48, 49, 38, 39, 31],
 [ 8, 46, 25, 69, 66, 53],
 [ 2, 37, 13, 52, 87, 58],
 [ 2, 30,  5, 29, 78, 67]]
```
Fewer than half of the errors land on a neighbouring label: 429 of 905 (47%). The rest are two or more steps away, so the model has not learned the ordinal structure well. Pants-fire is the hardest class (recall 0.15).

Artifacts (not committed):
- `artifacts/roberta_s{42,43,44}/`: the model bundles.
- `artifacts/predictions/roberta_s{seed}_{validation,test}.jsonl`: the predictions.
- `artifacts/predictions/roberta_metrics.json`: full metrics from `baselines.compute_metrics`.

Ishaan's `evaluation.py` is the authoritative metric source for the final report.

## Limitations
- Three seeds and no confidence intervals. The RoBERTa vs TF-IDF gap (about 0.03 test macro-F1) is about 3 seed standard deviations. That is suggestive, but not a significance test.
- Validation macro-F1 was still rising at epoch 3, so the epoch count is not tuned.
- Labels are historical PolitiFact ratings, not ground truth.
