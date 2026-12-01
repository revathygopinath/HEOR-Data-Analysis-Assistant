"""Tests for validation/data_dictionary.py (V2 Step 3)."""

from pathlib import Path

import pandas as pd
import pytest

from agent.tool_registry import ToolOutputs, run_tool
from tools.data_quality import assess_data_quality
from validation.data_dictionary import (DictionaryError, check_dictionary, dictionary_as_table,
                                        dictionary_to_rules, make_template, read_dictionary_file)

DATA = Path(__file__).resolve().parent.parent / "data"

DF = pd.DataFrame({
    "patient_id": ["P1", "P2", "P3", "P4"],
    "age": [45, 60, 150, 70],                       # 150 is not plausible
    "gender": ["F", "M", "Female", "F"],            # "Female" is not in F; M
    "insulin": [0, 1, 1, 0],                        # numbers used as codes
})


def table(rows: list[dict]) -> pd.DataFrame:
    """A small dictionary table, like one the user typed in."""
    cols = ["column", "label", "unit", "allowed_values", "min", "max"]
    return pd.DataFrame([{c: r.get(c) for c in cols} for r in rows])


GOOD = table([
    {"column": "age", "label": "Age", "unit": "years", "min": "18", "max": "100"},
    {"column": "gender", "label": "Sex", "allowed_values": "F; M"},
    {"column": "insulin", "allowed_values": "0; 1"},
])


# ---- 1. Template ----

def test_template_has_every_column_and_no_ranges():
    t = make_template(DF)
    assert t["column"].tolist() == list(DF.columns)
    assert t["min"].isna().all() and t["max"].isna().all()     # ranges must come from a human


def test_template_fills_allowed_values_seen_in_data():
    t = make_template(DF).set_index("column")
    assert t.loc["gender", "allowed_values"] == "F; Female; M"
    assert t.loc["insulin", "allowed_values"] == "0; 1"
    assert t.loc["age", "allowed_values"] == ""                 # a number, not a category


# ---- 2. Reading a file ----

def test_read_csv_dictionary_with_messy_headers():
    raw = b"Column, Allowed Values ,MIN\nage,,0\n"
    t = read_dictionary_file("dict.csv", raw)
    assert list(t.columns) == ["column", "label", "unit", "allowed_values", "min", "max"]
    assert t.loc[0, "min"] == "0"


def test_file_without_column_header_is_rejected():
    with pytest.raises(DictionaryError):
        read_dictionary_file("dict.csv", b"name,min\nage,0\n")


def test_other_file_types_are_rejected():
    with pytest.raises(DictionaryError):
        read_dictionary_file("dict.txt", b"column\nage\n")


# ---- 3. Checking ----

def test_good_dictionary_has_no_problems():
    dictionary, problems = check_dictionary(GOOD, DF)
    assert problems == []
    assert dictionary["age"] == {"label": "Age", "unit": "years", "allowed": None,
                                 "min": 18.0, "max": 100.0}
    assert dictionary["insulin"]["allowed"] == [0, 1]          # numbers, like the data


def test_min_bigger_than_max_is_an_error():
    _, problems = check_dictionary(table([{"column": "age", "min": "100", "max": "18"}]), DF)
    assert problems[0][0] == "error"


def test_text_in_min_is_an_error():
    _, problems = check_dictionary(table([{"column": "age", "min": "zero"}]), DF)
    assert problems[0][0] == "error"


def test_range_on_a_text_column_is_an_error():
    _, problems = check_dictionary(table([{"column": "gender", "min": "0"}]), DF)
    assert problems[0][0] == "error"


def test_unknown_column_is_only_a_warning():
    dictionary, problems = check_dictionary(table([{"column": "weight", "min": "30"}]), DF)
    assert problems == [("warning", "'weight' is in the dictionary but not in the data. "
                                    "This row is ignored.")]
    assert dictionary == {}


def test_dictionary_round_trip_to_table():
    dictionary, _ = check_dictionary(GOOD, DF)
    t = dictionary_as_table(dictionary).set_index("column")
    assert t.loc["gender", "allowed_values"] == "F; M"
    assert t.loc["insulin", "allowed_values"] == "0; 1"


# ---- 4. The quality check uses the user's rules ----

def test_rules_find_the_planted_problems():
    dictionary, _ = check_dictionary(GOOD, DF)
    ranges, allowed = dictionary_to_rules(dictionary)
    q = assess_data_quality(DF, ranges=ranges, allowed=allowed)
    found = {(p["column"], p["row_number"]) for p in q["unexpected_values"]}
    assert found == {("age", 3), ("gender", 3)}
    assert q["rules_source"] == "your data dictionary"


def test_only_min_given_means_no_upper_limit():
    dictionary, _ = check_dictionary(table([{"column": "age", "min": "50"}]), DF)
    ranges, _ = dictionary_to_rules(dictionary)
    q = assess_data_quality(DF, ranges=ranges, allowed={})
    assert [p["value"] for p in q["unexpected_values"]] == [45.0]    # 150 is fine: no max
    assert q["unexpected_values"][0]["reason"] == "below the plausible minimum (50)"


def test_no_dictionary_means_not_checked():
    # V2 Step 4: no built-in rules any more. No dictionary = this check is skipped.
    assert dictionary_to_rules(None) == (None, None)
    q = assess_data_quality(DF)
    assert q["unexpected_checked"] is False
    assert q["unexpected_values"] == []


def test_ai_tool_uses_the_dictionary():
    dictionary, _ = check_dictionary(GOOD, DF)
    result = run_tool("assess_data_quality", {}, DF, ToolOutputs(), dictionary=dictionary)
    assert result["n_unexpected_values"] == 2
    assert result["plausibility_rules_from"] == "your data dictionary"
    profile = run_tool("profile_dataset", {}, DF, ToolOutputs(), dictionary=dictionary)
    assert profile["labels_and_units"]["age"] == {"label": "Age", "unit": "years"}


def test_dictionary_never_changes_the_data():
    before = DF.copy()
    dictionary, _ = check_dictionary(GOOD, DF)
    ranges, allowed = dictionary_to_rules(dictionary)
    assess_data_quality(DF, ranges=ranges, allowed=allowed)
    pd.testing.assert_frame_equal(DF, before)


# ---- 5. The example dictionary for the CKD demo file ----

def test_ckd_example_dictionary_finds_the_planted_problems():
    """The old built-in CKD rules now live in a FILE (data/synthetic_ckd_dictionary.csv).
    With that file, the app finds the same 2 problems V1 found with its built-in rules."""
    df = pd.read_csv(DATA / "synthetic_ckd_patients.csv")
    path = DATA / "synthetic_ckd_dictionary.csv"
    dictionary, problems = check_dictionary(read_dictionary_file(path.name, path.read_bytes()), df)
    assert problems == []
    ranges, allowed = dictionary_to_rules(dictionary)
    found = assess_data_quality(df, ranges=ranges, allowed=allowed)["unexpected_values"]
    assert {(p["column"], p["value"]) for p in found} == {("age", 150.0), ("sex", "Unknown")}


def test_report_includes_the_dictionary():
    from tools.report import generate_report
    dictionary, _ = check_dictionary(GOOD, DF)
    pdf = generate_report(DF, "demo.csv", dictionary=dictionary)
    assert pdf.startswith(b"%PDF")
