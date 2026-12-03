# Can AI Detect Misinformation Without Relying on Keywords?

CS 4804 final project, Virginia Tech.
Anushka Nimbekar, Krish Bansal, Ishaan Gadkari, Omarfahdi Abed.

## What the project is

We classify short political statements from the LIAR dataset (Wang, 2017) into PolitiFact's six
truthfulness ratings, then test whether the models read the claim itself or lean on shortcuts:
who said it, which names it mentions, and single trigger words.

The models predict historical PolitiFact ratings. They do not check whether a claim is true, and
they should not be used to judge new claims, people or political groups.

## Results (official test split, 1,283 statements)

Macro-F1 is the main metric because the classes are imbalanced. Every model choice was made on
the validation split, and test labels were used once, after the models were frozen. RoBERTa is
the mean and standard deviation over seeds 42, 43 and 44.

| Model | Input | Selected | Val macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|---|---|
| Majority class | none | - | 0.054 | 0.057 | 0.208 |
| TF-IDF + LinearSVC | statement | C=0.3 | 0.243 | 0.219 | 0.246 |
| Metadata-only LogReg | speaker, party, state, job, subject, context | C=0.03 | 0.274 | 0.248 | 0.255 |
| TF-IDF + LogReg | statement | C=3, balanced | 0.266 | 0.251 | 0.251 |
| **RoBERTa-base** | statement | best epoch | 0.272 ± 0.009 | **0.279 ± 0.011** | **0.293 ± 0.002** |
| Metadata + credit counts | metadata + label counts | C=10, balanced | 0.384 | 0.380 | 0.386 |

The last row uses LIAR's credit-history counts, which include labels from the test split (see
"Data" below). It measures leakage, not skill.

RoBERTa per seed:

| Seed | Selected epoch | Val macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|---|
| 42 | 3 | 0.281 | 0.283 | 0.295 |
| 43 | 2 | 0.264 | 0.267 | 0.292 |
| 44 | 3 | 0.271 | 0.287 | 0.291 |

Shortcut tests (smaller means less dependence on that shortcut):

| Test | Metadata | TF-IDF | RoBERTa |
|---|---|---|---|
| Macro-F1 drop, speaker-disjoint 10-fold CV | 0.029 | 0.011 | 0.004 |
| Macro-F1 drop, unseen vs. seen speakers | 0.045 | 0.063 | 0.015 |
| Macro-F1 drop, named entities masked | - | 0.016 | 0.040 |
| Flip rate, "Obama" → "Bush" | - | 0.436 | 0.287 |
| Flip rate, Democrat ↔ Republican | - | 0.344 | 0.049 |
| Flip rate, leading "Says" removed | - | 0.143 | 0.148 |
| Flip rate, "percent" → "%" (control) | - | 0.272 | 0.051 |

What this shows:

- RoBERTa is the best model and barely depends on knowing the speaker, but it still uses the
  names a statement mentions. Masking entities costs it 0.040 macro-F1, mostly on pants-fire and
  barely-true.
- With no text at all, the metadata model nearly ties TF-IDF, because 84% of test statements come
  from speakers seen in training. Once speakers are held out it loses the most.
- TF-IDF is unstable under edits that shouldn't matter, so it is fitting individual words.
- Nobody does well. Statements average 18 tokens and the rating depends on evidence that isn't in
  the data. Only 47% of RoBERTa's errors land on a neighbouring label.

Plots are in `docs/report/figures/`.

## Data

LIAR v1.0 (author release, 2017-04-23), official split:

| Split | Rows | pants-fire | false | barely-true | half-true | mostly-true | true |
|---|---|---|---|---|---|---|---|
| train | 10,269 | 842 | 1,998 | 1,657 | 2,123 | 1,966 | 1,683 |
| validation | 1,284 | 116 | 263 | 237 | 248 | 251 | 169 |
| test | 1,283 | 92 | 250 | 214 | 267 | 249 | 211 |

Each row has 14 tab-separated fields: ID, label, statement, subject, speaker, job, state, party,
five credit-history counts and context. The files have no header and contain literal `"`
characters, so the loader reads them with quoting turned off.

Things to know about the data:

- **Labels** always use this order, ids 0 to 5: `pants-fire`, `false`, `barely-true`,
  `half-true`, `mostly-true`, `true`. Every module imports it from `labels.py`.
- **Speakers repeat across splits.** 84% of test rows (1,083) and 83% of validation rows come
  from a speaker who also appears in train.
- **Credit counts leak labels.** They are per-speaker totals that include the current
  statement's label and the labels of the speaker's validation and test statements. The loader
  subtracts each row's own label (`adj_*` columns), but the cross-split leak remains, so the
  metadata-only model leaves them out.
- A few statement texts repeat (for example "On Common Core."). We keep them to preserve the
  official split. No ID appears in two splits.

The dataset is for research use only; the original sources keep the copyright.

## Implementation

All code is one Python package, `src/liar_shortcut_audit/`.

| File | What it does |
|---|---|
| `labels.py` | The six-label mapping every module uses |
| `data.py` | Loads and validates the TSVs: row counts, labels, IDs, SHA-256 hashes, split integrity |
| `baselines.py` | TF-IDF with LogReg / calibrated LinearSVC, metadata-only LogReg, credit-count diagnostic |
| `train_transformer.py` | Fine-tunes RoBERTa-base and saves a model bundle |
| `inference.py` | Loads a bundle and writes predictions for a split |
| `probes.py` | One-word edits and flip rates |
| `serving.py` | Loads a bundle for the API; includes a mock predictor for tests |
| `evaluation.py` | Accuracy, macro and per-class precision / recall / F1, confusion matrices, plots |
| `robustness.py` | Entity masking, speaker-disjoint 10-fold CV, seen vs. unseen speakers |
| `api.py` | FastAPI service: `GET /health`, `POST /predict` |

**TF-IDF models.** Unigrams and bigrams, `min_df` 2, sublinear TF, lowercased. Grid search over
C ∈ {0.01, 0.03, 0.1, 0.3, 1, 3, 10} × class weight ∈ {none, balanced}, picked on validation
macro-F1. The metadata model one-hot encodes its six fields and maps empty values to a
`<missing>` category.

**RoBERTa.** `roberta-base` with a six-way classification head, statement text only. Settings in
`configs/roberta_base.yaml`: 3 epochs, learning rate 2e-5, batch 16, max length 128, weight decay
0.01, 6% warmup, AdamW with linear decay, gradient clipping at 1.0, fp16 on GPU, unweighted
cross-entropy. The epoch with the best validation macro-F1 is kept. Training one seed takes about
3 minutes on an RTX 4070 laptop GPU, and re-running from the same commit gives byte-identical
predictions.

**Model bundle.** A trained model is saved as a folder:

```
artifacts/roberta_s42/
  bundle.json            # labels, base model, max length, seed, git commit, selected epoch
  config.json            # Hugging Face config
  model.safetensors      # weights
  tokenizer.json, tokenizer_config.json
  training_summary.json  # per-epoch validation metrics
```

**Prediction files.** One JSON object per line, one file per model, split and seed, with
`example_id`, `gold_label`, `predicted_label`, `probabilities` (6 floats in label order, summing
to 1), `model_name`, `split` and `seed`. `evaluation.py` checks these rules when it loads a file.

**Entity masking.** spaCy `en_core_web_sm` 3.8.0 replaces each named entity with its type, such
as `[PERSON]`. Models stay frozen; 1,005 of 1,283 test statements change.

**Speaker-disjoint test.** All 12,836 statements are pooled and split with `StratifiedGroupKFold`
(10 folds, split seed 42) so no speaker is in two folds. The control uses random folds. This is a
stress test, not a benchmark score, since official test statements enter training here.

**Lexical probes.** Each probe makes one regex edit to every test statement it matches:
Obama → Bush, Obama → anonymized, Democrat ↔ Republican, Muslim → Christian, removing a leading
"Says", and percent → % as a control.

## Folder layout

| Path | Contents | In Git? |
|---|---|---|
| `src/`, `tests/`, `configs/` | Code, unit tests, hyperparameters | yes |
| `report/` | Final report (PDF and LaTeX source) | yes |
| `proposal/` | Original project proposal | yes |
| `docs/` | Interfaces, data dictionary, model card, protocols, experiment log, detailed results and plots | yes |
| `.github/workflows/ci.yml` | CI: lint, tests and a Docker smoke test on every push | yes |
| `Dockerfile`, `Makefile`, `pyproject.toml` | Container build, shortcuts, dependencies | yes |
| `data/raw/` | `train.tsv`, `valid.tsv`, `test.tsv` | no (download below) |
| `artifacts/roberta_s42`, `_s43`, `_s44` | The three trained RoBERTa bundles | no |
| `artifacts/predictions/` | RoBERTa validation and test predictions, `roberta_metrics.json` | no |
| `artifacts/probes/`, `artifacts/robustness/` | Probe and speaker-disjoint outputs | no |

A Git checkout has neither `data/raw/` nor `artifacts/`; the commands below recreate them. The trained
RoBERTa bundles can also be downloaded: see [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md#download-the-trained-weights).

## How to run it

Needs Python 3.11 or newer. A GPU is only needed to train RoBERTa. The commands are for bash
(macOS, Linux or Git Bash on Windows), run from the project folder.

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2"   # skip for a CUDA build
pip install -e ".[dev,analysis]"
python -m spacy download en_core_web_sm-3.8.0 --direct   # only for entity masking
```

With `make`: `make install-cpu` (or `make install` for CUDA torch), then `make install-analysis`.

### 2. Run the tests

```bash
ruff check src tests
HF_HUB_OFFLINE=1 pytest -q
```

The tests build tiny models locally, so they need no downloads or GPU.

### 3. Get and check the data

Skip the download if `data/raw/` already has the three files.

```bash
curl -L -o liar_dataset.zip https://www.cs.ucsb.edu/~william/data/liar_dataset.zip
unzip liar_dataset.zip -d liar_dataset
mkdir -p data/raw && cp liar_dataset/{train,valid,test}.tsv data/raw/
python -m liar_shortcut_audit.data --data-dir data/raw
```

The last command checks row counts, labels, IDs and hashes, and writes
`artifacts/data_audit.json`. The v1.0 zip's SHA-256 is
`611c1addad919743dde15822b87a60bfb760d8f85597f25289e34621800654c7`.

### 4. Classical baselines (CPU, about 5 minutes)

```bash
python -m liar_shortcut_audit.baselines --config configs/baseline_default.yaml
```

Writes predictions and metrics for every baseline to `artifacts/baselines/<model>/seed42/`.

### 5. RoBERTa

Train (skip if the bundles are already in `artifacts/`). Change `seed` in
`configs/roberta_base.yaml` for seeds 43 and 44.

```bash
python -m liar_shortcut_audit.train_transformer --config configs/roberta_base.yaml \
    --data-dir data/raw --output-dir artifacts/roberta_s42
```

Predict:

```bash
for s in 42 43 44; do for sp in validation test; do
  python -m liar_shortcut_audit.inference --bundle artifacts/roberta_s$s --data-dir data/raw \
    --split $sp --allow-test --out artifacts/predictions/roberta_s${s}_$sp.jsonl
done; done
```

### 6. Evaluation and plots

```bash
python -m liar_shortcut_audit.evaluation --predictions artifacts/baselines artifacts/predictions \
  --data-dir data/raw --out-dir artifacts/evaluation --figures-dir docs/report/figures
```

### 7. Shortcut tests

```bash
# Named-entity masking (models frozen)
python -m liar_shortcut_audit.robustness mask --data-dir data/raw --allow-test \
  --bundles artifacts/roberta_s42 artifacts/roberta_s43 artifacts/roberta_s44 \
  --out-dir artifacts/robustness/masking

# Speaker-disjoint 10-fold CV, classical models
python -m liar_shortcut_audit.robustness speaker --data-dir data/raw \
  --out-dir artifacts/robustness/speaker_disjoint

# Same for RoBERTa (GPU; run once per scheme: speaker-disjoint and pooled-random)
python -m liar_shortcut_audit.robustness speaker-roberta --data-dir data/raw \
  --split-seed 42 --scheme speaker-disjoint --out-dir artifacts/robustness/speaker_disjoint

# Seen vs. unseen speakers on the official test split
python -m liar_shortcut_audit.robustness seen-unseen --data-dir data/raw \
  --predictions artifacts/baselines artifacts/predictions --out-dir artifacts/robustness/seen_unseen

# Lexical probes
python -m liar_shortcut_audit.probes --data-dir data/raw --split test --allow-test \
  --bundles artifacts/roberta_s42 artifacts/roberta_s43 artifacts/roberta_s44 \
  --out-dir artifacts/probes
```

### 8. Prediction API

```bash
LIAR_MODEL_BUNDLE=artifacts/roberta_s42 uvicorn liar_shortcut_audit.api:app --port 8000
# without weights:
LIAR_USE_MOCK=1 uvicorn liar_shortcut_audit.api:app --port 8000
```

`make api` and `make api-mock` do the same. Open http://localhost:8000/docs for an interactive
page, or:

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"statement": "Says the unemployment rate has doubled since last year."}'
```

| Variable | Effect |
|---|---|
| `LIAR_MODEL_BUNDLE` | Bundle folder to load. A bad path stops startup with the loader's error |
| `LIAR_USE_MOCK=1` | Serve a mock model with no weights; overrides the bundle |
| `LIAR_DEVICE` | `cpu` or `cuda`; default is CUDA when available |

The response has `predicted_label`, `probabilities` for all six labels, `model_version` and a
disclaimer that this is a historical PolitiFact rating, not a fact-check. `statement` must be 1
to 2,000 characters; anything else, including extra fields such as `speaker`, returns 422. With
no model loaded, `/health` reports `no_model` and `/predict` returns 503.

### 9. Docker

```bash
docker build -t liar-shortcut-audit .
docker run --rm -p 8000:8000 -v "$PWD/artifacts/roberta_s42:/model:ro" liar-shortcut-audit
# without weights:
docker run --rm -p 8000:8000 -e LIAR_USE_MOCK=1 liar-shortcut-audit
```

The image is CPU-only (about 2.3 GB), runs as a non-root user, never contacts the Hugging Face
Hub, and mounts the weights at run time instead of copying them in. If the container can't read
the bundle, run `chmod -R a+rX artifacts/roberta_s42`.

## Use of AI tools

We used Claude, Anthropic's AI assistant, to help with parts of the implementation: writing and
debugging code, writing unit tests and drafting documentation. The team chose the research
question, the models and the experiments, ran the training and evaluation, and checked the
results before reporting them.

## Limitations

- The linear baselines are a single run; we ran no significance tests. The RoBERTa vs. TF-IDF gap
  is about three seed standard deviations.
- RoBERTa's validation score was still rising at epoch 3, so the epoch count isn't tuned.
- Entity masking has no random-word masking control.
- Six-way task only. These items are described in the Approaches and Metrics sections of the report
  (`report/`), which follow the proposal, but were **not done**: Naive Bayes, CNN, BiLSTM, BERT, text +
  metadata hybrids, the binary task, subject-disjoint splits, speaker masking, LIME / integrated
  gradients, label-reversing edits, mean absolute error and the paired bootstrap test.
- LIAR covers short statements from 2007 to 2016, so the models learn what PolitiFact's editors
  concluded then.

## Reference

Wang, W. Y. (2017). "Liar, Liar Pants on Fire": A New Benchmark Dataset for Fake News Detection.
ACL. https://aclanthology.org/P17-2067/
