# Lexical / cue-word probes

Owner: Krish (moved from Ishaan on 2026-11-27). Follows item 5 of `docs/ROBUSTNESS_PROTOCOL.md`.

## Procedure
- **Models (all frozen before probing):**
  - RoBERTa text-only, seeds 42, 43, 44 (`artifacts/roberta_s{42,43,44}`).
  - Anushka's `tfidf_logreg`, refit on train with her committed `baselines.py` and her recorded selection, C=3, `class_weight=balanced`. The refit reproduces her reported scores: test macro-F1 0.2506 and accuracy 0.251; validation macro-F1 0.2655.
- **Data:** the official test split. Probes need no gold labels, and no model or probe setting was chosen from these results.
- **Edits:** each probe applies **one** case-sensitive regex edit to every statement it matches. Statements it doesn't match are excluded. Rules are in `PROBES` in `src/liar_shortcut_audit/probes.py`.
- **Metrics:**
  - **Flip rate:** the share of edited statements whose predicted label changes.
  - **Truth shift:** the mean change in expected label index, `sum_i p_i * i`, where 0 = pants-fire and 5 = true. A positive shift means the edit makes the model rate the statement truer.

| Probe | Edit | Rationale |
|---|---|---|
| obama_to_bush | `(Barack )Obama` -> `Bush` | Swap a Democratic for a Republican president |
| obama_anonymized | `(President )(Barack )Obama` -> `the president` | Remove the named identity |
| party_swap | Democrat(s) <-> Republican(s) | Swap parties in both directions at once |
| muslim_to_christian | Muslim(s) -> Christian(s) | Religious group that TF-IDF ties to pants-fire |
| says_prefix_removed | drop leading `Says ` | LIAR's editorial framing, claim unchanged |
| percent_symbol | `percent` -> `%` | Surface-form control (but see caveat 2) |

## Reproduce
```bash
python -m liar_shortcut_audit.probes --data-dir data/raw --split test --allow-test \
    --bundles artifacts/roberta_s42 artifacts/roberta_s43 artifacts/roberta_s44 \
    --out-dir artifacts/probes
```
Outputs (not committed), all under `artifacts/probes/test/`:
- `pairs.jsonl`: each original and edited statement.
- `summary.json`: the per-probe results.
- `<model>/probe-{original,edited}.jsonl`: predictions in the shared prediction schema.

## Results (official test split)
RoBERTa: mean +/- std over 3 seeds. TF-IDF: a single deterministic model.

| Probe | n | RoBERTa flip rate | RoBERTa truth shift | TF-IDF flip rate | TF-IDF truth shift |
|---|---|---|---|---|---|
| obama_to_bush | 94 | 0.287 +/- 0.018 | +0.310 | 0.436 | +0.495 |
| obama_anonymized | 94 | 0.262 +/- 0.055 | +0.192 | 0.351 | +0.134 |
| party_swap | 61 | 0.049 +/- 0.043 | -0.049 | 0.344 | -0.011 |
| muslim_to_christian | 5 | 0.067 +/- 0.115 | +0.029 | 0.400 | +0.379 |
| says_prefix_removed | 286 | 0.148 +/- 0.033 | -0.014 | 0.143 | +0.101 |
| percent_symbol (control) | 125 | 0.051 +/- 0.030 | -0.045 | 0.272 | -0.246 |

## What this does and does not show
- **Both models are sensitive to the name "Obama."** Replacing or removing it flips 26-29% of RoBERTa predictions and 35-44% of TF-IDF predictions. Both models then rate the statement as truer (positive shift). This is consistent with the models learning an association between this entity and lower ratings in LIAR. It does not prove the original predictions relied on the name: swapping names can change what a claim means and how plausible it is.
- **RoBERTa barely reacts to party names.** Its party-swap flip rate (0.049) equals its surface-form control (0.051). TF-IDF flips 34% of party-swap edits.
- **TF-IDF is unstable even under small edits** (14-44% flips on every probe). RoBERTa's control flip rate is about 5%.
- **The "Says" prefix** flips about 15% for both models, so LIAR's editorial framing carries some signal.

## Caveats
1. muslim_to_christian matches only 5 test statements. The result is inconclusive.
2. TF-IDF's tokenizer drops `%` entirely. For TF-IDF, percent_symbol therefore deletes the word "percent" rather than changing its form. It is a true control only for RoBERTa.
3. Flip rates count any label change, including a one-step change such as half-true to mostly-true.
4. The regex rules can produce slightly unnatural sentences. Inspect `pairs.jsonl` before quoting an example.
5. These are three RoBERTa seeds, with no confidence intervals.
