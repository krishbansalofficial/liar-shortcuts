"""LIAR data ingestion, validation and split audit. Owner: Anushka.

Source: original author release, LIAR v1.0 (2017-04-23),
https://www.cs.ucsb.edu/~william/data/liar_dataset.zip (Wang, ACL 2017).
Place train.tsv, valid.tsv and test.tsv under ``data/raw/`` (never commit them).

The TSV files have no header, are tab-separated, UTF-8, and contain literal double
quotes inside statements, so they are parsed with quoting disabled.
See docs/DATA_DICTIONARY.md for the full column description.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

from .labels import LABEL_TO_CREDIT_COLUMN, LABELS, label_to_id

SPLITS: tuple[str, ...] = ("train", "validation", "test")
SPLIT_FILES: dict[str, str] = {"train": "train.tsv", "validation": "valid.tsv", "test": "test.tsv"}
SPLIT_ALIASES: dict[str, str] = {"valid": "validation", "val": "validation", "dev": "validation"}

# Official LIAR v1.0 row counts (match the proposal and the paper).
EXPECTED_ROWS: dict[str, int] = {"train": 10269, "validation": 1284, "test": 1283}
# SHA-256 of the LIAR v1.0 TSVs, recorded 2026-11-27 from the author release zip.
EXPECTED_SHA256: dict[str, str] = {
    "train": "23ef8cb7ff57b25c941100d0744039cebc595d65a67ea190f72b330a658d8c36",
    "validation": "8dd3d7ed1a11e78ed7df090c9eddb0f91147f895850c78d49dd7b4e88fd09a16",
    "test": "ee41e2c741e0019216952625145af8c4aa8c8d3057ec68284b134267bb845e6f",
}

CREDIT_COLUMNS: tuple[str, ...] = (
    "barely_true_count",
    "false_count",
    "half_true_count",
    "mostly_true_count",
    "pants_fire_count",
)
ADJUSTED_CREDIT_COLUMNS: tuple[str, ...] = tuple(f"adj_{c}" for c in CREDIT_COLUMNS)

# Column order of the raw 14-field TSV, renamed to snake_case.
RAW_COLUMNS: tuple[str, ...] = (
    "raw_id",
    "label",
    "statement",
    "subject",
    "speaker",
    "job",
    "state",
    "party",
    *CREDIT_COLUMNS,
    "context",
)
TEXT_METADATA_COLUMNS: tuple[str, ...] = ("subject", "speaker", "job", "state", "party", "context")

# Column order of the DataFrame returned by load_liar_split.
OUTPUT_COLUMNS: tuple[str, ...] = (
    "example_id",
    "split",
    "label",
    "label_id",
    "statement",
    *TEXT_METADATA_COLUMNS,
    *CREDIT_COLUMNS,
    *ADJUSTED_CREDIT_COLUMNS,
    "credit_adjust_clipped",
)


class DataValidationError(ValueError):
    """Raised when a LIAR file violates the expected schema or integrity checks."""


def canonical_split(split: str) -> str:
    split = SPLIT_ALIASES.get(split, split)
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS} (or 'valid').")
    return split


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_raw_rows(path: Path) -> list[list[str]]:
    rows: list[list[str]] = []
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
        for line_no, row in enumerate(reader, start=1):
            if len(row) != len(RAW_COLUMNS):
                raise DataValidationError(
                    f"{path.name}:{line_no}: expected {len(RAW_COLUMNS)} tab-separated fields, "
                    f"found {len(row)}."
                )
            rows.append(row)
    return rows


def load_liar_split(split: str, data_dir: Path | str, *, check_row_count: bool = True) -> pd.DataFrame:
    """Load one official LIAR split as a validated, deterministic DataFrame.

    Returns one row per statement, in file order, with columns ``OUTPUT_COLUMNS``:

    - ``example_id``: statement ID with the ``.json`` suffix removed (string, unique).
    - ``split``: ``"train"``, ``"validation"`` or ``"test"``.
    - ``label`` / ``label_id``: raw label string and its canonical index (labels.LABELS).
    - ``statement`` and text metadata fields: whitespace-stripped strings. Missing values
      are always the empty string ``""`` (never NaN).
    - raw credit-history counts (int) exactly as released; these include the speaker's
      statements in *every* split and are a label-leakage risk (see DATA_DICTIONARY.md).
    - ``adj_*`` counts: raw counts minus the current statement's own label (as the
      proposal and Wang 2017 recommend), clipped at 0.
    - ``credit_adjust_clipped``: True where the own-label count was already 0, i.e. the
      raw counts did not include the current statement.

    Raises DataValidationError on malformed rows, unknown labels, empty statements,
    non-integer counts, duplicate IDs, or (when check_row_count) an unexpected row count.
    """
    split = canonical_split(split)
    path = Path(data_dir) / SPLIT_FILES[split]
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Download LIAR v1.0 and place the TSVs in {Path(data_dir)}; "
            "see data/README.md."
        )

    df = pd.DataFrame(_read_raw_rows(path), columns=list(RAW_COLUMNS), dtype=str)
    for col in ("raw_id", "label", "statement", *TEXT_METADATA_COLUMNS):
        df[col] = df[col].str.strip()

    bad_labels = sorted(set(df["label"]) - set(LABELS))
    if bad_labels:
        raise DataValidationError(f"{path.name}: unknown labels {bad_labels}.")
    if (df["statement"] == "").any():
        raise DataValidationError(f"{path.name}: {(df['statement'] == '').sum()} empty statements.")
    if not df["raw_id"].str.fullmatch(r"\d+\.json").all():
        raise DataValidationError(f"{path.name}: IDs not of the form '<digits>.json'.")

    df["example_id"] = df["raw_id"].str.removesuffix(".json")
    dupes = df.loc[df["example_id"].duplicated(), "example_id"].tolist()
    if dupes:
        raise DataValidationError(f"{path.name}: duplicate IDs {dupes[:10]}.")

    for col in CREDIT_COLUMNS:
        if not df[col].str.fullmatch(r"\d+").all():
            raise DataValidationError(f"{path.name}: non-integer values in {col}.")
        df[col] = df[col].astype("int64")

    df["split"] = split
    df["label_id"] = df["label"].map(label_to_id).astype("int64")

    clipped = pd.Series(False, index=df.index)
    for col in CREDIT_COLUMNS:
        df[f"adj_{col}"] = df[col]
    for label, col in LABEL_TO_CREDIT_COLUMN.items():
        mask = df["label"] == label
        clipped |= mask & (df[col] == 0)
        df.loc[mask, f"adj_{col}"] = (df.loc[mask, col] - 1).clip(lower=0)
    df["credit_adjust_clipped"] = clipped

    if check_row_count and len(df) != EXPECTED_ROWS[split]:
        raise DataValidationError(
            f"{path.name}: expected {EXPECTED_ROWS[split]} rows for LIAR v1.0, found {len(df)}. "
            "Wrong release? Pass check_row_count=False only for non-official data."
        )
    return df[list(OUTPUT_COLUMNS)].reset_index(drop=True)


def load_liar(data_dir: Path | str, *, check_row_count: bool = True) -> dict[str, pd.DataFrame]:
    """Load all three official splits and fail if any example ID appears in two splits."""
    splits = {s: load_liar_split(s, data_dir, check_row_count=check_row_count) for s in SPLITS}
    seen: dict[str, str] = {}
    for name, df in splits.items():
        for example_id in df["example_id"]:
            if example_id in seen:
                raise DataValidationError(
                    f"example_id {example_id} appears in both {seen[example_id]} and {name}."
                )
            seen[example_id] = name
    return splits


def audit_splits(splits: dict[str, pd.DataFrame], data_dir: Path | str | None = None) -> dict:
    """Summarize integrity checks for the loaded splits (JSON-serializable)."""
    report: dict = {"splits": {}, "cross_split": {}}
    for name, df in splits.items():
        info = {
            "rows": len(df),
            "expected_rows": EXPECTED_ROWS.get(name),
            "label_counts": {label: int((df["label"] == label).sum()) for label in LABELS},
            "empty_values": {
                col: int((df[col] == "").sum()) for col in ("statement", *TEXT_METADATA_COLUMNS)
            },
            "unique_speakers": int(df["speaker"].nunique()),
            "duplicate_ids": int(df["example_id"].duplicated().sum()),
            "duplicate_statements_within_split": int(df["statement"].duplicated().sum()),
            "credit_adjust_clipped_rows": int(df["credit_adjust_clipped"].sum()),
            "mean_statement_whitespace_tokens": round(
                float(df["statement"].str.split().str.len().mean()), 2
            ),
        }
        if data_dir is not None:
            path = Path(data_dir) / SPLIT_FILES[name]
            info["sha256"] = sha256_file(path)
            info["sha256_matches_v1_0"] = info["sha256"] == EXPECTED_SHA256[name]
        report["splits"][name] = info

    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            da, db = splits[a], splits[b]
            key = f"{a}__{b}"
            shared_statements = set(da["statement"]) & set(db["statement"])
            shared_speakers = set(da["speaker"]) & set(db["speaker"])
            report["cross_split"][key] = {
                "shared_ids": len(set(da["example_id"]) & set(db["example_id"])),
                "shared_statement_texts": len(shared_statements),
                "shared_statement_examples": sorted(shared_statements)[:5],
                "shared_speakers": len(shared_speakers),
                f"{b}_rows_with_speaker_seen_in_{a}": int(db["speaker"].isin(da["speaker"]).sum()),
            }
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate and audit the LIAR splits.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/data_audit.json"))
    args = parser.parse_args(argv)

    report = audit_splits(load_liar(args.data_dir), data_dir=args.data_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
