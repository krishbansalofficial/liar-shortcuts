# Model card — draft

## Model
RoBERTa-base fine-tuned for six-way classification of LIAR political statements.

## Intended use
Research and educational analysis of predictions of historical PolitiFact ratings in the LIAR benchmark.

## Out-of-scope
Determining truth of new claims; moderation/enforcement; evaluating people or political groups; high-stakes decisions; publication without independent fact-checking.

## Data
LIAR: approximately 12.8K short political statements collected from PolitiFact (2007–2016 as described in the proposal), with six ratings and optional metadata.

## Evaluation
Fill only after experiments run. Report official test separately from speaker-disjoint and perturbation results. Macro-F1 is primary.

## Limitations
Small, historically bounded dataset; editorial labels; topic/speaker/language imbalance; shortcut risk; short statements omit evidence/context; model does not retrieve evidence or independently verify claims. Predictions can be wrong.
