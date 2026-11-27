"""Loader tests on tiny synthetic TSVs (CI has no LIAR data; never commit real data)."""

from pathlib import Path

import pytest

from liar_shortcut_audit import data
from liar_shortcut_audit.labels import LABELS

# raw_id, label, statement, subject, speaker, job, state, party,
# barely_true, false, half_true, mostly_true, pants_fire, context
TRAIN_ROWS = [
    ["1.json", "false", 'Says "X" is bad.', "taxes", "jane-doe", "Senator", "Ohio",
     "democrat", "0", "1", "0", "0", "0", "a speech"],
    ["2.json", "true", "Jobs grew 5%.", "economy,jobs", "john-roe", "", "", "republican",
     "1", "0", "0", "2", "0", ""],
    ["3.json", "pants-fire", " Aliens built roads. ", "transportation", "jane-doe",
     "Senator", "Ohio", "democrat", "0", "1", "0", "0", "0", "a tweet"],
]
VALID_ROWS = [
    ["4.json", "half-true", "Taxes rose.", "taxes", "john-roe", "", "", "republican",
     "1", "0", "1", "2", "0", "an interview"],
]
TEST_ROWS = [
    ["5.json", "mostly-true", "Crime fell.", "crime", "new-person", "Mayor", "Texas",
     "none", "0", "0", "0", "1", "0", "a debate"],
]


def write_tsv(path: Path, rows: list[list[str]]) -> None:
    path.write_text("".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    write_tsv(tmp_path / "train.tsv", TRAIN_ROWS)
    write_tsv(tmp_path / "valid.tsv", VALID_ROWS)
    write_tsv(tmp_path / "test.tsv", TEST_ROWS)
    return tmp_path


def load(split, data_dir):
    return data.load_liar_split(split, data_dir, check_row_count=False)


def test_schema_and_types(data_dir):
    df = load("train", data_dir)
    assert list(df.columns) == list(data.OUTPUT_COLUMNS)
    assert df["example_id"].tolist() == ["1", "2", "3"]
    assert (df["split"] == "train").all()
    assert df["label_id"].tolist() == [LABELS.index("false"), LABELS.index("true"),
                                       LABELS.index("pants-fire")]
    for col in data.CREDIT_COLUMNS + data.ADJUSTED_CREDIT_COLUMNS:
        assert str(df[col].dtype) == "int64"


def test_quotes_preserved_and_whitespace_stripped(data_dir):
    df = load("train", data_dir)
    assert df.loc[0, "statement"] == 'Says "X" is bad.'
    assert df.loc[2, "statement"] == "Aliens built roads."


def test_missing_values_are_empty_strings_not_nan(data_dir):
    df = load("train", data_dir)
    assert df.loc[1, "job"] == "" and df.loc[1, "state"] == "" and df.loc[1, "context"] == ""
    assert not df.isna().any().any()


def test_credit_adjustment_removes_own_label(data_dir):
    df = load("train", data_dir)
    # Row 1 is "false" with false_count 1 -> adjusted 0; other counts unchanged.
    assert df.loc[0, "false_count"] == 1 and df.loc[0, "adj_false_count"] == 0
    # Row 2 is "true": LIAR has no true count, so nothing is subtracted.
    assert df.loc[1, "adj_mostly_true_count"] == 2 and df.loc[1, "adj_barely_true_count"] == 1
    # Row 3 is "pants-fire" but pants_fire_count is 0: clipped at 0 and flagged.
    assert df.loc[2, "adj_pants_fire_count"] == 0
    assert df["credit_adjust_clipped"].tolist() == [False, False, True]


def test_split_aliases(data_dir):
    assert (load("valid", data_dir)["split"] == "validation").all()
    with pytest.raises(ValueError):
        load("holdout", data_dir)


def test_deterministic(data_dir):
    assert load("train", data_dir).equals(load("train", data_dir))


def test_official_row_count_enforced(data_dir):
    with pytest.raises(data.DataValidationError, match="expected 10269 rows"):
        data.load_liar_split("train", data_dir)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda r: r.__setitem__(1, "TRUE"), "unknown labels"),
        (lambda r: r.__setitem__(2, "   "), "empty statements"),
        (lambda r: r.__setitem__(9, "x"), "non-integer"),
        (lambda r: r.__setitem__(0, "abc"), "IDs not of the form"),
        (lambda r: r.pop(), "expected 14"),
    ],
)
def test_invalid_rows_rejected(tmp_path, mutate, message):
    rows = [list(r) for r in TRAIN_ROWS]
    mutate(rows[0])
    write_tsv(tmp_path / "train.tsv", rows)
    with pytest.raises(data.DataValidationError, match=message):
        load("train", tmp_path)


def test_duplicate_id_within_split_rejected(tmp_path):
    rows = [list(r) for r in TRAIN_ROWS]
    rows[1][0] = "1.json"
    write_tsv(tmp_path / "train.tsv", rows)
    with pytest.raises(data.DataValidationError, match="duplicate IDs"):
        load("train", tmp_path)


def test_cross_split_id_overlap_rejected(data_dir):
    write_tsv(data_dir / "test.tsv", [TRAIN_ROWS[0]])
    with pytest.raises(data.DataValidationError, match="appears in both"):
        data.load_liar(data_dir, check_row_count=False)


def test_missing_file_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        load("train", tmp_path)


def test_audit_report(data_dir):
    splits = data.load_liar(data_dir, check_row_count=False)
    report = data.audit_splits(splits, data_dir=data_dir)
    train = report["splits"]["train"]
    assert train["rows"] == 3
    assert train["label_counts"]["false"] == 1
    assert train["empty_values"]["job"] == 1
    assert train["credit_adjust_clipped_rows"] == 1
    assert train["sha256_matches_v1_0"] is False
    tv = report["cross_split"]["train__validation"]
    assert tv["shared_ids"] == 0 and tv["shared_speakers"] == 1
    assert tv["validation_rows_with_speaker_seen_in_train"] == 1
