"""Canonical LIAR labels. Owner: Anushka.

The six strings below are the exact raw values found in column 2 of the original
LIAR v1.0 TSV release (train/valid/test). The order is fixed from least to most
truthful and is the class-index order used by every model, prediction file, metric
and API response. Do not reorder or redefine labels elsewhere.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

LABELS: tuple[str, ...] = (
    "pants-fire",
    "false",
    "barely-true",
    "half-true",
    "mostly-true",
    "true",
)
NUM_LABELS = len(LABELS)
LABEL_TO_ID: dict[str, int] = {label: idx for idx, label in enumerate(LABELS)}
ID_TO_LABEL: dict[int, str] = {idx: label for idx, label in enumerate(LABELS)}

# Credit-history column for each label. "true" has no credit-history count in LIAR.
LABEL_TO_CREDIT_COLUMN: dict[str, str] = {
    "barely-true": "barely_true_count",
    "false": "false_count",
    "half-true": "half_true_count",
    "mostly-true": "mostly_true_count",
    "pants-fire": "pants_fire_count",
}


def validate_label_mapping() -> None:
    """Raise if the canonical mapping is not six unique, consistently indexed labels."""
    if len(LABELS) != 6 or len(set(LABELS)) != 6:
        raise ValueError("Expected exactly six unique LIAR labels.")
    for idx, label in enumerate(LABELS):
        if LABEL_TO_ID[label] != idx or ID_TO_LABEL[idx] != label:
            raise ValueError(f"Inconsistent mapping for label {label!r}.")


def label_to_id(label: str) -> int:
    """Map a raw LIAR label string to its canonical class index."""
    try:
        return LABEL_TO_ID[label]
    except KeyError:
        raise ValueError(f"Unknown LIAR label {label!r}; expected one of {LABELS}.") from None


def id_to_label(idx: int) -> str:
    """Map a canonical class index back to its raw LIAR label string."""
    try:
        return ID_TO_LABEL[int(idx)]
    except KeyError:
        raise ValueError(f"Label id {idx!r} out of range 0..{NUM_LABELS - 1}.") from None


def encode_labels(labels: Iterable[str]) -> list[int]:
    return [label_to_id(label) for label in labels]


def decode_labels(ids: Sequence[int]) -> list[str]:
    return [id_to_label(idx) for idx in ids]


validate_label_mapping()
