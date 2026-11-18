# Shared interfaces — freeze on Day 1

## Canonical labels
Anushka defines the exact six-label source strings and order in labels.py. Every model, metric, prediction file and API response must use it.

## Data loader
Proposed: load_liar_split(split: str, data_dir: Path) -> pandas.DataFrame.
Required columns: label, statement, speaker, subject, job, state, party, context, available credit-history fields. Normalize missing values consistently.

## Prediction artifact
JSONL record should include example_id, gold_label, predicted_label, probabilities in canonical order, model_name, split, seed. Keep large artifacts outside Git.

## Model bundle
Krish and Omarfahdi agree on directory layout, tokenizer/model serialization, labels metadata, model version/git commit, inference callable before implementation.

## API
POST /predict accepts {"statement":"A sample political claim."}. Response includes predicted_label, probabilities keyed by label, model_version and disclaimer. This is classification, not source retrieval or fact verification.
