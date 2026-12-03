# Can AI Detect Misinformation Without Relying on Keywords?

Anushka Nimbekar, Krish Bansal, Ishaan Gadkari, Omarfahdi Abed. Virginia Tech.

## 1. Summary

We ask whether six-way truthfulness classification on LIAR depends on what a statement says or on shortcuts such as speaker identity, named entities and particular words. Models predict historical PolitiFact ratings. They do not check facts.

- RoBERTa reaches 0.279 test macro-F1 (mean of 3 seeds), TF-IDF 0.251 and metadata alone 0.248. All text models stay low on this six-way task.
- Masking named entities lowers RoBERTa macro-F1 from 0.279 to 0.239 and changes 23.4% of its predictions. TF-IDF drops from 0.251 to 0.235.
- Holding speakers out lowers pooled macro-F1 from 0.247 to 0.236 for TF-IDF and from 0.253 to 0.224 for metadata.
- On official test statements from unseen speakers, RoBERTa scores 0.264 against 0.279 for seen speakers. The unseen group has only 200 statements.
- Replacing "Obama" with "Bush" changes 28.7% of RoBERTa predictions, compared with 5.1% for the percent-sign control.

The text models react to names, and the metadata model loses accuracy on speakers it has not seen. These tests do not show that any single cue causes a prediction.

## 2. Data

We use the LIAR v1.0 author release (Wang, 2017) with its official split of 10,269 training, 1,284 validation and 1,283 test statements. File checksums match. Labels run from pants-fire to true. Of the test statements, 1,083 come from speakers who also appear in training. The speaker credit counts include labels from every split. We subtract each row's own label, but the counts still leak, so the metadata-only model excludes them.

## 3. Methods

- **TF-IDF.** Unigrams and bigrams with logistic regression or a calibrated linear SVM, statement text only.
- **Metadata only.** Logistic regression on speaker, party, state, job, subject and context.
- **Credit-count diagnostic.** The metadata model plus adjusted credit counts.
- **RoBERTa-base.** Statement text only, 3 epochs, learning rate 2e-5, batch size 16, maximum length 128, seeds 42, 43 and 44.
- **Selection.** Every choice uses validation macro-F1. Test labels play no part.
- **Metrics.** Macro-F1 is primary. We also report accuracy, macro precision and recall, per-class scores and confusion matrices.

## 4. Results

### Official split

Six-way task. Hyperparameters and checkpoints come from validation macro-F1. Seeds with more than one value show mean +/- sample standard deviation.

#### Test

| Model | Seeds | Accuracy | Macro P | Macro R | Macro F1 |
|---|---|---|---|---|---|
| RoBERTa-base (text) | 42, 43, 44 | 0.293 +/- 0.002 | 0.305 +/- 0.003 | 0.277 +/- 0.006 | 0.279 +/- 0.011 |
| TF-IDF + LogReg (text) | 42 | 0.251 | 0.248 | 0.256 | 0.251 |
| Metadata-only LogReg | 42 | 0.255 | 0.281 | 0.244 | 0.248 |
| TF-IDF + LinearSVC (text) | 42 | 0.246 | 0.255 | 0.226 | 0.219 |
| Majority class | 42 | 0.208 | 0.035 | 0.167 | 0.057 |
| Metadata + credit counts (leakage diagnostic) | 42 | 0.390 | 0.384 | 0.383 | 0.382 |

![Test macro-F1 by model](figures/test_macro_f1.png)

#### Validation

| Model | Seeds | Accuracy | Macro P | Macro R | Macro F1 |
|---|---|---|---|---|---|
| RoBERTa-base (text) | 42, 43, 44 | 0.284 +/- 0.005 | 0.297 +/- 0.011 | 0.272 +/- 0.008 | 0.272 +/- 0.009 |
| TF-IDF + LogReg (text) | 42 | 0.264 | 0.264 | 0.271 | 0.266 |
| Metadata-only LogReg | 42 | 0.269 | 0.328 | 0.264 | 0.274 |
| TF-IDF + LinearSVC (text) | 42 | 0.266 | 0.268 | 0.254 | 0.243 |
| Majority class | 42 | 0.193 | 0.032 | 0.167 | 0.054 |
| Metadata + credit counts (leakage diagnostic) | 42 | 0.385 | 0.388 | 0.388 | 0.385 |

The credit-count model includes label totals from every split. Treat its score as a measure of leakage.

#### Per-class test F1

| Model | pants-fire | false | barely-true | half-true | mostly-true | true |
|---|---|---|---|---|---|---|
| RoBERTa-base (text) | 0.232 | 0.345 | 0.249 | 0.269 | 0.327 | 0.251 |
| TF-IDF + LogReg (text) | 0.244 | 0.316 | 0.237 | 0.210 | 0.238 | 0.258 |
| Metadata-only LogReg | 0.275 | 0.290 | 0.138 | 0.260 | 0.288 | 0.239 |
| TF-IDF + LinearSVC (text) | 0.161 | 0.343 | 0.102 | 0.257 | 0.240 | 0.214 |
| Majority class | 0.000 | 0.000 | 0.000 | 0.345 | 0.000 | 0.000 |
| Metadata + credit counts (leakage diagnostic) | 0.296 | 0.434 | 0.448 | 0.424 | 0.432 | 0.256 |

#### Per-class test precision and recall

| Model (precision / recall) | pants-fire | false | barely-true | half-true | mostly-true | true |
|---|---|---|---|---|---|---|
| RoBERTa-base (text) | 0.360 / 0.174 | 0.325 / 0.372 | 0.317 / 0.206 | 0.260 / 0.282 | 0.290 / 0.379 | 0.280 / 0.250 |
| TF-IDF + LogReg (text) | 0.209 / 0.293 | 0.329 / 0.304 | 0.246 / 0.229 | 0.224 / 0.199 | 0.234 / 0.241 | 0.247 / 0.270 |
| Metadata-only LogReg | 0.462 / 0.196 | 0.248 / 0.348 | 0.212 / 0.103 | 0.232 / 0.296 | 0.283 / 0.293 | 0.253 / 0.227 |
| TF-IDF + LinearSVC (text) | 0.244 / 0.120 | 0.304 / 0.392 | 0.310 / 0.061 | 0.213 / 0.326 | 0.222 / 0.261 | 0.238 / 0.194 |
| Majority class | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.208 / 1.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| Metadata + credit counts (leakage diagnostic) | 0.258 / 0.348 | 0.458 / 0.412 | 0.467 / 0.430 | 0.450 / 0.401 | 0.438 / 0.426 | 0.233 / 0.284 |

#### Confusion matrix, RoBERTa seed 42, test

| Gold \ predicted | pants-fire | false | barely-true | half-true | mostly-true | true |
|---|---|---|---|---|---|---|
| pants-fire | 14 | 29 | 14 | 13 | 9 | 13 |
| false | 5 | 92 | 30 | 42 | 43 | 38 |
| barely-true | 9 | 48 | 49 | 38 | 39 | 31 |
| half-true | 8 | 46 | 25 | 69 | 66 | 53 |
| mostly-true | 2 | 37 | 13 | 52 | 87 | 58 |
| true | 2 | 30 | 5 | 29 | 78 | 67 |

![RoBERTa confusion matrix](figures/confusion_roberta-base-text-only.png)

| Model | Seed | Errors on a neighboring label | All errors | Share |
|---|---|---|---|---|
| RoBERTa-base (text) | 42 | 429 | 905 | 0.474 |
| RoBERTa-base (text) | 43 | 471 | 908 | 0.519 |
| RoBERTa-base (text) | 44 | 454 | 910 | 0.499 |
| TF-IDF + LogReg (text) | 42 | 422 | 961 | 0.439 |
| Metadata-only LogReg | 42 | 427 | 956 | 0.447 |


## 5. Robustness

### Named-entity masking

spaCy `en_core_web_sm` 3.8.0 replaces each named entity in the test statement with its type, such as `[PERSON]`. Models stay frozen. 1,005 of 1,283 test statements change.

#### All test statements

| Model | n | Macro F1 original | Macro F1 masked | Drop | Accuracy original | Accuracy masked | Flip rate |
|---|---|---|---|---|---|---|---|
| RoBERTa-base (text) | 1283 | 0.279 +/- 0.011 | 0.239 +/- 0.007 | 0.040 +/- 0.006 | 0.293 +/- 0.002 | 0.272 +/- 0.009 | 0.234 +/- 0.037 |
| TF-IDF + LogReg (text) | 1283 | 0.251 | 0.235 | 0.016 | 0.251 | 0.241 | 0.258 |

#### Changed statements only

| Model | n | Macro F1 original | Macro F1 masked | Drop | Accuracy original | Accuracy masked | Flip rate |
|---|---|---|---|---|---|---|---|
| RoBERTa-base (text) | 1005 | 0.277 +/- 0.008 | 0.230 +/- 0.004 | 0.047 +/- 0.010 | 0.288 +/- 0.001 | 0.261 +/- 0.012 | 0.298 +/- 0.047 |
| TF-IDF + LogReg (text) | 1005 | 0.245 | 0.227 | 0.018 | 0.244 | 0.231 | 0.329 |

![Effect of entity masking](figures/entity_masking.png)

#### Drop in per-class F1 (positive means masking hurt)

| Model | pants-fire | false | barely-true | half-true | mostly-true | true |
|---|---|---|---|---|---|---|
| RoBERTa-base (text) | +0.104 | +0.020 | +0.096 | +0.001 | +0.017 | +0.002 |
| TF-IDF + LogReg (text) | +0.040 | +0.004 | +0.044 | +0.015 | -0.017 | +0.008 |

#### Masked spans

| Entity type | Spans masked |
|---|---|
| PERSON | 606 |
| GPE | 477 |
| ORG | 376 |
| NORP | 209 |
| LAW | 27 |
| LOC | 25 |
| EVENT | 11 |
| WORK_OF_ART | 9 |
| FAC | 8 |
| PRODUCT | 7 |
| LANGUAGE | 1 |

#### Representative errors, RoBERTa seed 42

These were correct before masking and show the largest falls in gold-label probability.

| Masked statement | Gold | Prediction after masking | Gold probability drop |
|---|---|---|---|
| [PERSON] November [ORG]. | pants-fire | false | 0.425 |
| [GPE] [NORP] just voted to impose [LAW] law on women. | pants-fire | false | 0.343 |
| Says [GPE] Gov. [PERSON] made a late-night visit to Kinkos to forge President [PERSON] birth certificate two days before [PERSON] unveiled it to the media. | pants-fire | false | 0.341 |

#### Audit of 50 random test statements

An AI assistant made the first pass on a fixed random sample (NumPy seed 0). The team then checked it by hand and corrected it; the counts below are the corrected ones.

| Outcome | Statements |
|---|---|
| No problem found | 40 |
| At least one problem | 10 |
| Missed an entity | 3 |
| Masked a word that names nothing | 4 |
| Wrong type or span | 4 |

One statement can fall in more than one problem row. Missed examples include "Obamacare" and "Great Society". False masks include "beholden" and the "AAA" bond rating.

#### Reading these results

The drop fits with both models using entity names, with the largest falls on pants-fire and barely-true. It does not isolate the cause. Placeholders never appear in training, TF-IDF reads `[PERSON]` as the word "person", and masking can remove meaning. We did not run a control that masks random words, so we cannot separate lost entity information from damaged text.

### Speaker-disjoint stress test

We pool all 12,836 statements and run 10-fold cross-validation twice. In one run each speaker stays inside a single fold. The control assigns folds at random. Both stratify by label, use split seed 42, select on a validation fold and test every statement once. Official test statements enter training here, so these scores are not benchmark results.

| Model | Official test | Random pooled | Random per fold | Disjoint pooled | Disjoint per fold | Random minus disjoint | Official minus disjoint |
|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg (text) | 0.251 | 0.247 | 0.247 +/- 0.012 | 0.236 | 0.235 +/- 0.010 | 0.011 | 0.014 |
| Metadata-only LogReg | 0.248 | 0.253 | 0.251 +/- 0.016 | 0.224 | 0.221 +/- 0.014 | 0.029 | 0.024 |
| Majority class | 0.057 | 0.057 | 0.057 +/- 0.000 | 0.057 | 0.057 +/- 0.000 | 0.000 | 0.001 |

![Random and speaker-disjoint folds](figures/speaker_disjoint.png)

| Model | Scheme | Accuracy | Macro P | Macro R | Macro F1 |
|---|---|---|---|---|---|
| Majority class | speaker-disjoint | 0.206 | 0.034 | 0.167 | 0.057 |
| TF-IDF + LogReg (text) | speaker-disjoint | 0.238 | 0.235 | 0.242 | 0.236 |
| Metadata-only LogReg | speaker-disjoint | 0.226 | 0.226 | 0.237 | 0.224 |
| Majority class | pooled-random | 0.206 | 0.034 | 0.167 | 0.057 |
| TF-IDF + LogReg (text) | pooled-random | 0.248 | 0.246 | 0.252 | 0.247 |
| Metadata-only LogReg | pooled-random | 0.252 | 0.255 | 0.252 | 0.253 |

#### Speaker-disjoint test folds

| Fold | Test rows | Test speakers | Largest speaker share |
|---|---|---|---|
| 0 | 1286 | 330 | 0.479 |
| 1 | 1289 | 309 | 0.138 |
| 2 | 1282 | 340 | 0.268 |
| 3 | 1281 | 339 | 0.232 |
| 4 | 1286 | 335 | 0.119 |
| 5 | 1281 | 333 | 0.169 |
| 6 | 1285 | 330 | 0.117 |
| 7 | 1282 | 336 | 0.143 |
| 8 | 1283 | 325 | 0.093 |
| 9 | 1281 | 341 | 0.147 |

Fold sizes stay close, but one speaker (barack-obama, 616 statements) makes up almost half of fold 0.

#### Reading these results

Metadata loses more than text when speakers are held out, which fits with part of its score coming from speaker identity. It still scores far above the majority class using party, job, state, subject and context. The TF-IDF gap is about one fold standard deviation, so treat it as weak evidence. We ran no significance test. RoBERTa was later retrained on the same folds (split seed 42, training seed 42): pooled macro-F1 is 0.276 on random folds and 0.273 on speaker-disjoint folds, a gap of 0.004 that is within fold noise.

### Seen and unseen speakers on the official test split

No retraining. We split the official test predictions by whether the speaker appears in train.

| Model | Seen macro F1 | Seen accuracy | Unseen macro F1 | Unseen accuracy |
|---|---|---|---|---|
| RoBERTa-base (text) | 0.279 +/- 0.016 | 0.295 +/- 0.006 | 0.264 +/- 0.023 | 0.277 +/- 0.026 |
| TF-IDF + LogReg (text) | 0.258 | 0.260 | 0.195 | 0.200 |
| Metadata-only LogReg | 0.254 | 0.253 | 0.209 | 0.265 |
| TF-IDF + LinearSVC (text) | 0.224 | 0.253 | 0.187 | 0.205 |
| Majority class | 0.060 | 0.220 | 0.042 | 0.145 |
| Metadata + credit counts (leakage diagnostic) | 0.416 | 0.424 | 0.192 | 0.205 |

| Speakers | n | pants-fire | false | barely-true | half-true | mostly-true | true |
|---|---|---|---|---|---|---|---|
| seen | 1083 | 0.065 | 0.189 | 0.167 | 0.220 | 0.192 | 0.167 |
| unseen | 200 | 0.110 | 0.225 | 0.165 | 0.145 | 0.205 | 0.150 |

TF-IDF, metadata and credit-count models score lower on unseen speakers. RoBERTa's seeds disagree in size and direction, the unseen group is small, and the two groups differ in label mix.


## 6. Lexical probes

Each probe makes one edit to matching test statements. A flip means the predicted label changed.

| Probe | n | RoBERTa flip rate | TF-IDF flip rate |
|---|---|---|---|
| obama_to_bush | 94 | 0.287 +/- 0.018 | 0.436 |
| obama_anonymized | 94 | 0.262 +/- 0.055 | 0.351 |
| party_swap | 61 | 0.049 +/- 0.043 | 0.344 |
| muslim_to_christian | 5 | 0.067 +/- 0.115 | 0.400 |
| says_prefix_removed | 286 | 0.148 +/- 0.033 | 0.143 |
| percent_symbol | 125 | 0.051 +/- 0.030 | 0.272 |

Both models react to the name "Obama". RoBERTa changes about as often after a party swap as after the percent-sign control. TF-IDF drops the `%` character, so that probe deletes a word for TF-IDF and is a control only for RoBERTa. The Muslim-to-Christian probe matches 5 statements and is inconclusive. A flip shows sensitivity to an edit, and an edit can also change meaning.

## 7. Deployment

A FastAPI service serves the text-only RoBERTa model with `/health` and `/predict`. It accepts only the statement, returns all six probabilities and attaches a disclaimer. The Docker image runs on CPU and mounts the weights at run time. CI runs lint, tests and a container smoke test with a mock model. The seed 42 model was also served from the container. The service has no authentication or rate limiting. See [deployment.md](deployment.md).

## 8. Limitations

- LIAR labels are historical PolitiFact ratings on short political statements from one period.
- RoBERTa uses 3 seeds, and the seed 42 validation score was still rising at the last epoch. The official-split baselines use one seed.
- We ran no bootstrap or other significance tests.
- Entity masking has no random-masking control, and the tagger makes mistakes.
- The proposal also planned BERT-base, CNN and BiLSTM models, Naive Bayes, text plus metadata hybrids, the binary task, ordinal metrics, subject-disjoint splits, speaker masking, integrated gradients, LIME and label-reversing edits. We did not complete these.

## 9. Reproducibility

Code and commands are in this repository. See [results.md](results.md), [data_baselines.md](data_baselines.md), [training.md](training.md) and [lexical_probes.md](lexical_probes.md).

## References

- Wang, W. Y. (2017). "Liar, Liar Pants on Fire": A New Benchmark Dataset for Fake News Detection. ACL. https://aclanthology.org/P17-2067/
- Liu, Y. et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692.
