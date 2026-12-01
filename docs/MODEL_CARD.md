# Model card — draft

## Model
RoBERTa-base fine-tuned for six-way classification of LIAR political statements.

## Intended use
Research and educational analysis of predictions of historical PolitiFact ratings in the LIAR benchmark.

## Out-of-scope
Determining truth of new claims; moderation/enforcement; evaluating people or political groups; high-stakes decisions; publication without independent fact-checking.

## Data
LIAR: approximately 12.8K short political statements collected from PolitiFact (2007–2016 as described in the proposal), with six ratings and optional metadata.

## Training procedure
- Input: `statement` text only (no speaker, party, subject, or credit-history fields).
- Base model: `roberta-base`; hyperparameters in `configs/roberta_base.yaml` (lr 2e-5, wd 0.01, warmup 6%, 3 epochs, batch 16, max_length 128, seed 42).
- Loss: unweighted cross-entropy. Optimizer: AdamW with linear warmup/decay; grad-norm clip 1.0; fp16 on CUDA.
- Selection: epoch with the highest validation macro-F1 (ties keep the earlier epoch). Test labels are never loaded during training.
- Command: `python -m liar_shortcut_audit.train_transformer --config configs/roberta_base.yaml --data-dir <LIAR dir> --output-dir <bundle dir>`.
- Run 1 (2026-11-27, seed 42): RTX 4070 Laptop GPU, 190 s for 3 epochs, epoch 3 selected. Validation macro-F1 0.281, accuracy 0.287. Seeds 43 and 44 were trained the same way.

## Evaluation
Official LIAR v1.0 split. Test was evaluated once, after each model was selected by validation macro-F1.
- **Primary model (seed 42):** test macro-F1 **0.283**, accuracy 0.295.
- **Over 3 seeds (42, 43, 44):** test macro-F1 0.279 +/- 0.011, validation macro-F1 0.272 +/- 0.009.
- **Baselines (test macro-F1):** TF-IDF + LogReg 0.251; metadata-only 0.248; metadata + credit counts 0.380, which is a leakage diagnostic, not a fair comparator.
- **Weakest class:** pants-fire (test F1 0.212, recall 0.15). Only 47% of seed-42 test errors (429 of 905) go to a neighbouring label.
- **Lexical probes (official test, 3 seeds):** removing or replacing "Obama" flips 26-29% of predictions toward "truer". Swapping party names flips 5%, the same as the surface-form control. See `docs/report/lexical_probes.md`.
- **Speaker-disjoint stress test (not a benchmark score):** retrained with the same config on Ishaan's 10-fold cross-validation over all 12,836 statements (split seed 42, training seed 42). Pooled macro-F1 0.273 when no test speaker appears in training vs. 0.276 on random folds (per fold 0.271 +/- 0.014 vs. 0.275 +/- 0.015). The 0.004 gap is within fold noise, smaller than for TF-IDF (0.011) and metadata-only (0.029). Protocol: `docs/ROBUSTNESS_PROTOCOL.md`.
- **Entity masking (Ishaan, models frozen):** replacing every named entity with its type lowers test macro-F1 from 0.279 to 0.239 (3 seeds) and changes 23% of predictions; the loss is mostly in pants-fire and barely-true. See `docs/report/results.md`.
- Details: `docs/report/training.md`. Report official test separately from speaker-disjoint and perturbation results. Macro-F1 is primary.

## Limitations
Small, historically bounded dataset; editorial labels; topic/speaker/language imbalance; shortcut risk; short statements omit evidence/context; model does not retrieve evidence or independently verify claims. Predictions can be wrong.
