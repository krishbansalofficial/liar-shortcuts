# Robustness audit protocol

Required comparisons:
1. TF-IDF vs text-only RoBERTa.
2. Metadata-only vs text-only.
3. Original official test text vs named-entity-masked text.
4. Official split vs speaker-disjoint stress test.
5. Original vs controlled lexical probes.

For every comparison report sample count, model/checkpoint, split, transformation, metric delta, representative errors and confounds.

A drop after entity masking is consistent with entity sensitivity, not proof of causal identity reliance. Masking can damage grammar/content. Speaker-disjoint changes distribution. Lexical edits may alter meaning unexpectedly.
