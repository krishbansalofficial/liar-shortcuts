# Agent and contributor operating contract

## Mission
Build a reproducible six-class LIAR statement classifier and audit shortcut reliance. This is not a fact-verification product.

## Non-negotiable constraints
1. Preserve the official LIAR train/validation/test split for primary results.
2. Never tune, select checkpoints, or set thresholds using test labels.
3. Keep raw data, checkpoints, tokens, and secrets out of Git.
4. Use one canonical six-label mapping across all modules.
5. Every metric must identify task, split, seed, and model variant.
6. Macro-F1 is the primary six-class selection metric; accuracy is secondary.
7. Speaker-disjoint evaluation is a separate stress test, not the official benchmark.
8. Predictions are historical fact-checker labels, not independent truth verification.
9. Never fabricate metrics, successful runs, or deployment status.
10. Coordinate shared interfaces before changing them.

## Branch and PR contract
- Branches: feat/<area>-<short-name>, fix/<area>-<short-name>, docs/<short-name>.
- One coherent change per PR; include tests and exact commands/results.
- Do not merge changes that alter the label order or data schema without review.

## Required agent handoff
Every agent returns: implementation summary, files changed, exact commands, test results, assumptions, limitations, and next dependency.
