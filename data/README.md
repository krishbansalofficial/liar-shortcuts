# Data directory

Place original LIAR TSV files locally:
- raw/train.tsv
- raw/valid.tsv
- raw/test.tsv

Never commit raw data. Preserve official split. Expected counts from proposal: 10,269 train, 1,284 validation, 1,283 test. Confirm release version. Statement is primary input; six-way label is target. Proposal says remove current statement's own label from speaker credit-history counts before using those features. Record source/version and preprocessing in docs/EXPERIMENT_LOG.md.
