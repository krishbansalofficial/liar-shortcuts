# LIAR data dictionary

Owner: Anushka. Verified against the LIAR v1.0 TSVs on 2026-11-27; see
`artifacts/data_audit.json`, which `python -m liar_shortcut_audit.data` regenerates.

## Raw file format
- Three files: `train.tsv`, `valid.tsv` and `test.tsv`. There is no header row.
- Fields are tab-separated and the files are UTF-8.
- Every row in all three files has exactly 14 fields.
- Statements contain literal `"` characters, so the files must be parsed with quoting
  disabled. `data.py` uses `csv.QUOTE_NONE`.

| # | Raw meaning (author README) | Loader column | Type | Empty values (train / val / test) |
|---|---|---|---|---|
| 1 | Statement ID, `[ID].json` | `example_id` (`.json` removed) | str | 0 |
| 2 | Label | `label`, `label_id` | str, int | 0 |
| 3 | Statement | `statement` | str | 0 |
| 4 | Subject(s), comma-separated | `subject` | str | 0 |
| 5 | Speaker (slug, e.g. `barack-obama`) | `speaker` | str | 0 |
| 6 | Speaker's job title | `job` | str | 2901 / 345 / 328 |
| 7 | State | `state` | str | 2208 / 279 / 264 |
| 8 | Party affiliation | `party` | str | 0 (`none` is a category) |
| 9 | Barely-true count | `barely_true_count` | int | 0 |
| 10 | False count | `false_count` | int | 0 |
| 11 | Half-true count | `half_true_count` | int | 0 |
| 12 | Mostly-true count | `mostly_true_count` | int | 0 |
| 13 | Pants-on-fire count | `pants_fire_count` | int | 0 |
| 14 | Context (venue/location) | `context` | str | 100 / 12 / 17 |

Columns the loader adds:
- `split`: one of `train`, `validation` or `test`.
- `adj_<count>`: the five credit counts with the current statement's own label removed.
- `credit_adjust_clipped`: marks rows where that adjustment hit zero (see below).

**Missing values:** the loader strips whitespace from every text field. Missing values are
always the empty string `""` and never NaN. The metadata baselines map `""` to a
`<missing>` category.

## Labels
The six raw strings, in canonical order from `labels.py`:
`pants-fire`, `false`, `barely-true`, `half-true`, `mostly-true`, `true`, with ids 0 to 5.

| Split | Rows | pants-fire | false | barely-true | half-true | mostly-true | true |
|---|---|---|---|---|---|---|---|
| train | 10,269 | 842 | 1,998 | 1,657 | 2,123 | 1,966 | 1,683 |
| validation | 1,284 | 116 | 263 | 237 | 248 | 251 | 169 |
| test | 1,283 | 92 | 250 | 214 | 267 | 249 | 211 |

The most frequent test class is `half-true` (267 rows), so a majority-class model gets
20.81% test accuracy. This matches the 20.8% in the proposal. The mean statement length is
17.9 whitespace tokens.

## Split integrity (audit results)
- **IDs:** no ID is duplicated within a split, and no ID appears in more than one split.
- **SHA-256:** all three files match v1.0.
- **Repeated statement text:** this is identical wording, not leaked IDs.
  - 17 repeats within train.
  - 5 texts shared between train and validation, and 4 between train and test. Examples
    include "On Common Core." and "Social Security is a Ponzi scheme."
  - These are kept, to preserve the official split.
- **Speaker overlap:** most evaluation statements come from speakers who also appear in
  train.
  - 1,063 of 1,284 validation rows (83%).
  - 1,083 of 1,283 test rows (84%).
  - So in the official split, a model can partly identify a statement's speaker. This is
    why the speaker-disjoint stress test matters.

## Credit-history counts: label-leakage audit
The author README says columns 9–13 are the speaker's "total credit history count,
including the current statement". These counts leak label information in two ways.

1. **Own label.** Each count includes the label of the statement being classified.
   - The loader's `adj_*` columns subtract 1 from the count matching the row's own label,
     as Wang (2017) and the proposal recommend.
   - `true` has no count column, so nothing is subtracted for `true` rows.
   - For 34 rows (28 train, 1 validation, 5 test), the own-label count was already 0. The
     README's claim doesn't hold for these rows, so the adjustment is clipped at 0 and the
     row is flagged in `credit_adjust_clipped`.
2. **Other splits.** The counts are a single snapshot per speaker, taken from their whole
   history, so they also count the speaker's validation and test statements. Adjustment
   does not remove this. A training row's features therefore contain aggregated test labels.

**Policy:**
- The credit counts are excluded from the "metadata-only" baseline (`metadata_logreg`).
- They appear only in `metadata_credit_logreg`, which is reported separately as a
  leakage diagnostic.
- They must never be described as harmless metadata.
- The RoBERTa model is text-only and never sees them.

## Fields used by each baseline
| model_name | Fields |
|---|---|
| `majority` | none (training class priors only) |
| `tfidf_logreg`, `tfidf_linearsvc` | `statement` only |
| `metadata_logreg` | `speaker`, `party`, `state`, `job`, `subject`, `context` |
| `metadata_credit_logreg` | the `metadata_logreg` fields plus the five `adj_*` counts (leakage diagnostic) |

Preprocessing for the metadata fields:
- `speaker`, `party`, `state` and `job` are lowercased, have whitespace collapsed and edge
  punctuation trimmed, and are one-hot encoded. Categories seen fewer than 2 times in train
  are pooled into an "infrequent" bucket, and unseen categories are mapped to it.
- `subject` is split on commas and multi-hot encoded.
- `context` is encoded as binary unigrams and bigrams (min_df 2).
- The adjusted counts are transformed with `log1p` and then standardized.
