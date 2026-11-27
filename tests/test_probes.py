"""Lexical probes: edits are single-factor and the metrics are computed correctly."""
import json

import numpy as np
import pandas as pd
import pytest

from liar_shortcut_audit import probes


def test_edits_are_targeted_and_unmatched_rows_dropped():
    texts = pd.Series(["Says Obama raised taxes.", "Democrats and Republicans agree.",
                       "Muslims are 1 percent.", "Nothing to edit here."])
    assert probes.apply_probe(texts, "obama_to_bush").tolist() == ["Says Bush raised taxes."]
    assert probes.apply_probe(texts, "party_swap").tolist() == ["Republicans and Democrats agree."]
    assert probes.apply_probe(texts, "muslim_to_christian").tolist() == ["Christians are 1 percent."]
    assert probes.apply_probe(texts, "says_prefix_removed").tolist() == ["Obama raised taxes."]
    assert probes.apply_probe(texts, "percent_symbol").tolist() == ["Muslims are 1 %."]
    full_name = pd.Series(["Barack Obama won."])
    assert probes.apply_probe(full_name, "obama_to_bush").tolist() == ["Bush won."]
    anon = probes.apply_probe(pd.Series(["President Barack Obama said it."]), "obama_anonymized")
    assert anon.tolist() == ["The president said it."]


def test_lowercase_unmatched_statement_is_dropped_by_every_probe():
    texts = pd.Series(["over 50 jobs were lost.", "obama-era rules (lowercase) stay."])
    for name in probes.PROBES:
        assert probes.apply_probe(texts, name).empty, name
    assert probes.apply_probe(pd.Series(["more Democrats voted."]), "party_swap").tolist() == [
        "more Republicans voted."]


def test_probe_summary_flip_rate_and_truth_shift():
    orig = np.eye(6)[[0, 0, 5, 3]]          # predictions: pants-fire, pants-fire, true, half-true
    edit = np.eye(6)[[0, 5, 5, 4]]          # one flip to true (+5), one +1, two unchanged
    out = probes.probe_summary(orig, edit)
    assert out == {"n": 4, "flip_rate": 0.5, "mean_truth_shift": pytest.approx(1.5)}


def test_run_probes_writes_schema_and_pairs(tmp_path):
    df = pd.DataFrame({"example_id": ["1", "2", "3"], "label": ["true", "false", "half-true"],
                       "statement": ["Obama won.", "Says jobs grew 2 percent.", "No match."]})

    def predict(texts):  # "fake model": rates any text mentioning Bush as true
        return np.array([np.eye(6)[5 if "Bush" in t else 1] for t in texts])

    summary = probes.run_probes(df, {"fake": (predict, 0)}, tmp_path)
    assert summary["results"]["fake"]["obama_to_bush"] == {
        "n": 1, "flip_rate": 1.0, "mean_truth_shift": 4.0}
    assert summary["results"]["fake"]["percent_symbol"]["flip_rate"] == 0.0
    rec = json.loads((tmp_path / "fake" / "probe-edited.jsonl").read_text().splitlines()[0])
    assert set(rec) == {"example_id", "gold_label", "predicted_label", "probabilities",
                        "model_name", "split", "seed"}
    assert rec["split"] == "probe-edited" and rec["example_id"].endswith("::obama_to_bush")
    pairs = (tmp_path / "pairs.jsonl").read_text().splitlines()
    assert len(pairs) == 4  # obama_to_bush, obama_anonymized, says_prefix_removed, percent_symbol


def test_cli_refuses_test_without_flag(tmp_path):
    with pytest.raises(SystemExit):
        probes.main(["--data-dir", str(tmp_path), "--split", "test", "--bundles", str(tmp_path),
                     "--out-dir", str(tmp_path)])
