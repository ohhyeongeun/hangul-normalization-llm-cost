"""Offline checks for the archived measurements. Run with pytest."""
import csv
import json
from pathlib import Path

from summarize import analyze

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text())


def test_fixture():
    report = read("results.json")
    rows = report["rows"]
    assert len(rows) == 9
    assert {(r["build"], r["metadata"]) for r in rows} == {
        (build, state) for build in ("b13793", "parent", "pr") for state in ("absent", "false", "true")
    }
    for row in rows:
        on = row["build"] == "pr" and row["metadata"] == "true"
        assert row["syllables"] == 11172
        assert row["syllable_matches"] == (11172 if on else 0)
        assert row["loaded_nfc"] == (row["metadata"] == "true")
        assert len(row["cases"]) == 12
        for name, values in row["cases"].items():
            assert values["client_nfc"] == values["nfc"]
            assert (values["raw"] == values["nfc"]) == (on or name in {"compat", "ascii", "boundary"})


def test_original_tokenizers():
    reports = read("tokenizer_audit.json")
    assert set(reports) == {"qwen", "hyper"}
    for report in reports.values():
        assert report["nfc_key"] == "absent"
        conditions = report["conditions"]
        assert len(conditions) == 8
        for name, row in conditions.items():
            restored = name.endswith("/nfc") or name == "pr/nfc/nfd"
            assert row["hf_matches"] == (300 if restored else 0)
            baseline = "parent/ids/nfc" if restored else "parent/ids/nfd"
            assert row["tokens"] == conditions[baseline]["tokens"]


def test_paired():
    expected = read("accuracy.json")
    audit = read("tokenizer_audit.json")
    with (HERE / "paired.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 600
    for model in ("qwen", "hyper"):
        subset = [row for row in rows if row["model"] == model]
        assert [int(row["i"]) for row in subset] == list(range(300))
        assert analyze(subset) == expected[model]
        for a, b in [("before_nfd", "after_nfd"), ("before_nfc", "after_nfc"),
                     ("after_nfc", "enabled_nfd")]:
            assert all(r[a + "_tokens"] == r[b + "_tokens"] for r in subset)
        assert expected[model]["enabled_nfd"]["tokens"] == audit[model]["conditions"]["pr/nfc/nfd"]["tokens"]
