"""Canonical LIAR labels; verify exact raw TSV strings before training."""
LABELS = ("pants-fire", "false", "barely-true", "half-true", "mostly-true", "true")
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}
ID_TO_LABEL = {idx: label for idx, label in enumerate(LABELS)}

def validate_label_mapping():
    if len(LABELS) != 6 or len(set(LABELS)) != 6:
        raise ValueError("Expected exactly six unique LIAR labels.")
