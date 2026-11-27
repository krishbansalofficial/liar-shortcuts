import pytest

from liar_shortcut_audit import labels


def test_canonical_order_is_frozen():
    # Exact raw strings from the LIAR v1.0 TSVs, least to most truthful.
    assert labels.LABELS == (
        "pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"
    )
    assert labels.NUM_LABELS == 6


def test_mapping_round_trips():
    labels.validate_label_mapping()
    for idx, label in enumerate(labels.LABELS):
        assert labels.label_to_id(label) == idx
        assert labels.id_to_label(idx) == label
    assert labels.decode_labels(labels.encode_labels(labels.LABELS)) == list(labels.LABELS)


@pytest.mark.parametrize("bad", ["True", "pants on fire", "barely_true", "", "half true"])
def test_unknown_label_rejected(bad):
    with pytest.raises(ValueError):
        labels.label_to_id(bad)


@pytest.mark.parametrize("bad", [-1, 6, 99])
def test_out_of_range_id_rejected(bad):
    with pytest.raises(ValueError):
        labels.id_to_label(bad)


def test_credit_columns_cover_every_label_except_true():
    assert set(labels.LABEL_TO_CREDIT_COLUMN) == set(labels.LABELS) - {"true"}
