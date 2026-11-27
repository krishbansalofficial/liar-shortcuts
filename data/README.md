# Data directory

Owner: Anushka. Raw data is **never committed** (`data/raw/` is gitignored).

## Getting the data
Source: the original author release of LIAR v1.0 (2017-04-23), linked from Wang (ACL 2017),
https://aclanthology.org/P17-2067/.

```bash
curl -L -o liar_dataset.zip https://www.cs.ucsb.edu/~william/data/liar_dataset.zip
unzip liar_dataset.zip -d liar_dataset
mkdir -p data/raw && cp liar_dataset/{train,valid,test}.tsv data/raw/
```

Expected layout:
- `data/raw/train.tsv` (10,269 rows)
- `data/raw/valid.tsv` (1,284 rows)
- `data/raw/test.tsv` (1,283 rows)

SHA-256 of the v1.0 zip (downloaded 2026-11-27):
`611c1addad919743dde15822b87a60bfb760d8f85597f25289e34621800654c7`.
The per-file hashes are in `EXPECTED_SHA256` in `src/liar_shortcut_audit/data.py`.
The dataset is for research use only; the original sources hold the copyright.

## Verifying it
```bash
python -m liar_shortcut_audit.data --data-dir data/raw   # writes artifacts/data_audit.json
```
The loader fails if the files have the wrong row counts, a malformed row, an unknown label,
an empty statement, a non-integer count, or an ID that is duplicated or appears in two splits.
The audit also reports whether the SHA-256 hashes match v1.0.

## Rules
- Preserve the official train/validation/test split for primary results.
- The statement text is the primary input and the six-way label is the target.
- The credit-history count columns leak labels. See `docs/DATA_DICTIONARY.md` before using them.

Column definitions are in `docs/DATA_DICTIONARY.md`. The loader API is in `docs/INTERFACES.md`.
