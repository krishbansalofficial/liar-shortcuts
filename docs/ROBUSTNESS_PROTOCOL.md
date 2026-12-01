# Robustness audit protocol

Required comparisons:
1. TF-IDF vs text-only RoBERTa.
2. Metadata-only vs text-only.
3. Original official test text vs named-entity-masked text.
4. Official split vs speaker-disjoint stress test.
5. Original vs controlled lexical probes.

For every comparison report sample count, model/checkpoint, split, transformation, metric delta, representative errors and confounds.

A drop after entity masking is consistent with entity sensitivity, not proof of causal identity reliance. Masking can damage grammar/content. Speaker-disjoint changes distribution. Lexical edits may alter meaning unexpectedly.

## Named-entity masking (items 1 and 3)
- Models stay frozen. Only the test statement changes.
- spaCy `en_core_web_sm` 3.8.0 tags entities. Each PERSON, NORP, FAC, ORG, GPE, LOC, PRODUCT, EVENT, WORK_OF_ART, LAW or LANGUAGE span becomes `[TYPE]`.
- Numbers, dates, times, money, percentages, quantities and ordinals stay.
- Report macro-F1 and accuracy before and after on all test rows and on changed rows only, the flip rate, per-class F1 changes and representative errors.
- Audit a random sample of 50 test statements (NumPy seed 0) for missed entities and wrong masks.
- Confounds: placeholders never appear in training text, TF-IDF reads `[PERSON]` as the word "person", and the tagger makes mistakes.

## Speaker-disjoint stress test (item 4)
- Pool the three official splits (12,836 rows).
- Normalize speakers by lowercasing and collapsing whitespace. A row with no speaker forms its own group.
- `StratifiedGroupKFold` with 10 folds, shuffled, split seed 42. No speaker crosses folds.
- 10-fold cross-validation: for fold k, test is fold k, validation is fold (k+1) mod 10 and train is the other eight. Select hyperparameters on validation and predict test once.
- Report macro-F1 over all pooled test predictions, plus the mean and standard deviation over folds. A single fold is not representative, because one speaker holds close to half of one fold.
- Control: the same procedure without grouping (`StratifiedKFold`).
- The stress test reuses official test rows for training, so never compare it as a benchmark score.
