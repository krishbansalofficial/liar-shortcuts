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
**Status: frozen (Ishaan, 2026-11-30). Same fields as the earlier draft, so existing files need no conversion.** Anushka and Krish: please confirm in the handoff.

One UTF-8 JSON object per line, one file per model, split and seed (and per fold in the stress test). Files stay outside Git.

| Key | Type | Rule |
|---|---|---|
| `example_id` | str | From the loader; unique within a file. Probe files append `::<probe>`. |
| `gold_label` | str | Canonical label string. |
| `predicted_label` | str | Canonical label with the highest probability. |
| `probabilities` | list of 6 floats | Canonical label order, non-negative, sum to 1 within 1e-4. |
| `model_name` | str | Same value on every line. |
| `split` | str | `validation`, `test`, `probe-original`, `probe-edited`, `test-original`, `test-masked`, `speaker-disjoint-test` or `pooled-random-test`. Same value on every line. |
| `seed` | int | Training seed (split seed for the stress-test baselines). Same value on every line. |

`evaluation.load_predictions(path)` enforces these rules. `evaluation.py` scores only `validation` and `test` files; the other splits belong to the stress tests.

## Model bundle
**Status: frozen (Krish, 2026-11-27; split accepted by the team).** Owner: Krish. Omarfahdi consumes it.

Directory written by `train_transformer.py` (best validation-macro-F1 epoch only), kept outside Git:
```
<bundle_dir>/
  bundle.json              # metadata, below
  config.json              # HF model config (id2label/label2id = canonical labels)
  model.safetensors        # weights
  tokenizer.json, tokenizer_config.json, special_tokens_map.json, ...
  training_summary.json    # per-epoch validation metrics, runtime, device
```
`bundle.json` required keys: `bundle_format_version` (int, currently 1), `labels` (must equal
`labels.LABELS` in order), `model_name`, `base_model`, `text_column`, `max_length`, `seed`,
`git_commit`, `selected_checkpoint` (epoch + validation metrics), `created_at`, `config`.

Inference callable (`liar_shortcut_audit.inference`):
```python
bundle = ModelBundle.load(bundle_dir, device=None)   # validates version + label order
bundle.predict(["statement", ...])  # -> [{"predicted_label": str, "probabilities": {label: float}}]
bundle.predict_proba(texts)         # -> np.ndarray (n, 6), canonical label order
bundle.model_version                # "<model_name>@<git_commit[:12]>"
```
Input is statement text only; no speaker or metadata. `bundle.json` also records
`git_dirty_src_or_configs` (true if the code differed from `git_commit` when it was trained).

**Serving adapter** (`liar_shortcut_audit.serving`, owner Krish). `api.py` imports only this:
```python
from liar_shortcut_audit.serving import DISCLAIMER, MockPredictor, load_predictor
predictor = load_predictor(bundle_dir)   # real bundle (lazy torch import)
predictor = MockPredictor()              # tests: no weights; fixed output "half-true"
predictor.predict(texts)  # -> [{"predicted_label": str, "probabilities": {label: float}}]
predictor.model_version   # str
```
Suggested environment variable for the bundle path: `LIAR_MODEL_BUNDLE` (the API owner decides).

## API
**Status: implemented (Omarfahdi, 2026-11-29).** Owner: Omarfahdi. Code: `src/liar_shortcut_audit/api.py`; tests: `tests/test_api.py`. This is classification, not source retrieval or fact verification.

Predictor selection at startup (via Krish's `serving.py` only):

| Env var | Effect |
|---|---|
| `LIAR_USE_MOCK=1` | `MockPredictor()`; no weights (demos, CI smoke test). Takes precedence. |
| `LIAR_MODEL_BUNDLE=<dir>` | `load_predictor(<dir>)`. A bad path or invalid bundle stops startup with the loader's error. |
| `LIAR_DEVICE` | Optional `cpu` / `cuda` passed to `load_predictor`. |
| neither set | Service starts; `/health` reports `no_model`; `/predict` returns 503. |

`GET /health` -> 200:
```json
{"status": "ok", "model_loaded": true, "model_version": "roberta-base-text-only@d9114514416f",
 "api_version": "0.1.0", "labels": ["pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"]}
```
`status` is `"no_model"` (and `model_version` null) when no predictor is configured.

`POST /predict`, body `{"statement": "A sample political claim."}`:
- `statement` is required, a string, 1–2000 characters, and not blank. Leading/trailing whitespace is stripped before inference.
- Any other field (e.g. `speaker`) is rejected with 422: the served model is text-only.
- 200 response: `predicted_label` (str), `probabilities` (all six labels, canonical order, sum to 1), `model_version` (str), `disclaimer` (`serving.DISCLAIMER`).
- 422 for invalid input; 503 if no model is loaded.

Interactive docs are at `/docs` (OpenAPI schema at `/openapi.json`).
