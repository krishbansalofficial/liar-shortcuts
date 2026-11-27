# Shared interfaces — freeze on Day 1

## Canonical labels
Status: **frozen** (Anushka, 2026-11-27; verified against raw LIAR v1.0 TSVs).

`liar_shortcut_audit.labels.LABELS` holds the six labels in this order:

| id | label |
|---|---|
| 0 | `pants-fire` |
| 1 | `false` |
| 2 | `barely-true` |
| 3 | `half-true` |
| 4 | `mostly-true` |
| 5 | `true` |

These are the exact raw strings from the TSVs, ordered from least to most truthful.

- Every model, metric, prediction file and API response must use this order.
- A probability vector is a list of 6 floats indexed by these ids.
- Use `label_to_id`, `id_to_label`, `encode_labels` and `decode_labels`. Don't build your
  own mapping.
- Unknown strings and ids raise `ValueError`.

## Data loader
Status: **implemented** (Anushka, 2026-11-27).

```python
from liar_shortcut_audit.data import load_liar, load_liar_split
splits = load_liar("data/raw")                   # {"train", "validation", "test"} -> DataFrame
val = load_liar_split("validation", "data/raw")  # "valid" is accepted as an alias
```

**Behavior**
- Returns one row per statement, in file order, with a 0..n-1 index. The output is
  deterministic.
- By default, enforces the official v1.0 row counts. Pass `check_row_count=False` only for
  test fixtures.
- Raises `DataValidationError` if a file has:
  - the wrong number of fields;
  - an unknown label;
  - an empty statement;
  - a non-integer count;
  - a duplicate ID.
- `load_liar` also raises if an ID appears in two splits.

**Columns** (`data.OUTPUT_COLUMNS`)

| Column | Type | Notes |
|---|---|---|
| `example_id` | str | Raw ID without `.json`. Use this as `example_id` in prediction artifacts. |
| `split` | str | `train`, `validation` or `test`. |
| `label` | str | Canonical label string. |
| `label_id` | int | Canonical label index. |
| `statement` | str | The only input for the text models. |
| `subject`, `speaker`, `job`, `state`, `party`, `context` | str | Whitespace-stripped. A missing value is `""`, never NaN. |
| `barely_true_count`, `false_count`, `half_true_count`, `mostly_true_count`, `pants_fire_count` | int | Raw credit-history counts. **Label leakage risk.** |
| `adj_<count>` | int | The same counts with the row's own label subtracted, clipped at 0. These still leak labels from other splits. |
| `credit_adjust_clipped` | bool | True where the raw count did not include the row's own label. |

Text models (TF-IDF, RoBERTa) must read only `statement`. For the credit-count leakage
policy and per-field statistics, see `docs/DATA_DICTIONARY.md`.

## Prediction artifact
JSONL record should include example_id, gold_label, predicted_label, probabilities in canonical order, model_name, split, seed. Keep large artifacts outside Git.

## Model bundle
Krish and Omarfahdi agree on directory layout, tokenizer/model serialization, labels metadata, model version/git commit, inference callable before implementation.

## API
POST /predict accepts {"statement":"A sample political claim."}. Response includes predicted_label, probabilities keyed by label, model_version and disclaimer. This is classification, not source retrieval or fact verification.
