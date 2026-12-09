"""Tests for Part B Step 1: the per-patient baseline table (Table 1).

The small table below has 6 ROWS but only 4 PATIENTS. Every expected number
was worked out by hand (shown in the comments), so we know the right answer.

  patient  visit_date   age  sex     diabetes  egfr
  P1       2021-03-01   50   Male    Yes       40     <- later visit (not baseline)
  P1       2021-01-01   52   Male    Yes       30     <- P1's FIRST visit = baseline
  P2       2021-02-01   60   Female  No        50
  P3       2021-02-01   70   Female  No        (empty)
  P4       2021-05-01   80   Male    No        60     <- P4's first visit = baseline
  P4       2021-06-01   81   Male    No        61

Baseline rows: P1 (52), P2 (60), P3 (70), P4 (80)
  Age: mean (52+60+70+80)/4 = 65.5
       SD: squares of (-13.5, -5.5, 4.5, 14.5) = 443, / 3 = 147.67, sqrt = 12.2
       median 65.0, Q1 = 58.0, Q3 = 72.5 (pandas' usual "linear" method)
  Sex: Female 2 of 4 = 50.0%, Male 2 of 4 = 50.0%   (per ROW it would be Male 4 of 6)
  eGFR: 30, 50, 60 -> mean 46.7; 1 of 4 patients missing = 25.0%
"""

import pandas as pd
import pytest

from agent.tool_registry import ToolOutputs, run_tool
from tools.baseline_table import (BaselineError, _num, baseline_as_dataframe, group_columns,
                                  make_baseline_table, one_row_per_patient)

TYPES = {"patient_id": "id", "visit_date": "date", "age": "numerical",
         "sex": "categorical", "diabetes": "binary", "egfr": "numerical"}


@pytest.fixture
def df():
    return pd.DataFrame({
        "patient_id": ["P1", "P1", "P2", "P3", "P4", "P4"],
        "visit_date": ["2021-03-01", "2021-01-01", "2021-02-01", "2021-02-01",
                       "2021-05-01", "2021-06-01"],
        "age": [50, 52, 60, 70, 80, 81],
        "sex": ["Male", "Male", "Female", "Female", "Male", "Male"],
        "diabetes": ["Yes", "Yes", "No", "No", "No", "No"],
        "egfr": [40, 30, 50, None, 60, 61],
    })


def cell(table, characteristic, column_start="Overall"):
    """The value in one cell, found by its row label and the start of its column name."""
    column = next(c for c in table["columns"] if c.startswith(column_start))
    row = next(r for r in table["rows"] if r["Characteristic"].strip() == characteristic)
    return row[column]


# ---- 1. One row per patient ----

def test_keeps_each_patients_first_visit(df):
    baseline, note = one_row_per_patient(df, TYPES)
    assert list(baseline["patient_id"]) == ["P1", "P2", "P3", "P4"]
    assert list(baseline["age"]) == [52, 60, 70, 80]      # P1's 2021-01-01 row, not the first row
    assert "6 rows for 4 patients" in note and "visit_date" in note


def test_without_a_date_column_uses_the_first_row_in_the_file(df):
    types = dict(TYPES, visit_date="categorical")
    baseline, note = one_row_per_patient(df.drop(columns="visit_date"),
                                         {k: v for k, v in types.items() if k != "visit_date"})
    assert list(baseline["age"]) == [50, 60, 70, 80]      # P1's first row in the file
    assert "first row in the file" in note


def test_without_an_id_column_every_row_is_a_patient(df):
    baseline, note = one_row_per_patient(df, dict(TYPES, patient_id="categorical"))
    assert len(baseline) == 6 and "No ID column" in note


def test_rows_with_an_empty_id_are_left_out_and_counted_in_the_note(df):
    df.loc[6] = [None, "2021-07-01", 90, "Male", "No", 70]
    baseline, note = one_row_per_patient(df, TYPES)
    assert len(baseline) == 4
    assert "1 row(s) with an empty patient_id were left out" in note


def test_the_uploaded_data_is_not_changed(df):
    before = df.copy()
    make_baseline_table(df, TYPES, group_by="diabetes")
    pd.testing.assert_frame_equal(df, before)


# ---- 2. The numbers in Table 1 (hand-checked, see the top of this file) ----

def test_overall_column_counts_patients_not_rows(df):
    table = make_baseline_table(df, TYPES)
    assert table["columns"] == ["Characteristic", "Overall (N=4)"]
    assert table["n_patients"] == 4 and table["n_rows_in_file"] == 6


def test_number_rows(df):
    table = make_baseline_table(df, TYPES)
    assert cell(table, "Mean (SD)") == "65.5 (12.2)"              # the first Mean row = age
    assert cell(table, "Median [Q1, Q3]") == "65.0 [58.0, 72.5]"


def test_category_rows_are_per_patient(df):
    table = make_baseline_table(df, TYPES)
    assert cell(table, "Female") == "2 (50.0%)"
    assert cell(table, "Male") == "2 (50.0%)"          # per ROW it would be 4 of 6


def test_missing_values_get_their_own_row(df):
    table = make_baseline_table(df, TYPES)
    labels = [r["Characteristic"].strip() for r in table["rows"]]
    egfr_at = labels.index("egfr")
    assert table["rows"][egfr_at + 1]["Overall (N=4)"] == "46.7 (15.3)"   # 30, 50, 60
    assert labels[egfr_at + 3] == "Missing, n (%)"
    assert table["rows"][egfr_at + 3]["Overall (N=4)"] == "1 (25.0%)"
    assert labels.count("Missing, n (%)") == 1         # only egfr has a missing value


# ---- 3. Split by a group ----

def test_split_by_group(df):
    table = make_baseline_table(df, TYPES, group_by="diabetes")
    assert table["columns"] == ["Characteristic", "Overall (N=4)",
                                "diabetes: No (N=3)", "diabetes: Yes (N=1)"]
    assert cell(table, "Mean (SD)", "diabetes: No") == "70.0 (10.0)"   # 60, 70, 80
    assert cell(table, "Mean (SD)", "diabetes: Yes") == "52.0 (-)"     # 1 patient: no SD
    assert cell(table, "Female", "diabetes: No") == "2 (66.7%)"
    # the group column itself is not repeated as a row
    assert not any(r["Characteristic"].startswith("diabetes") for r in table["rows"])


def test_patients_without_a_group_value_are_only_in_overall(df):
    df.loc[2, "diabetes"] = None                       # P2
    table = make_baseline_table(df, TYPES, group_by="diabetes")
    assert "diabetes: No (N=2)" in table["columns"]
    assert any("1 patient(s) with no diabetes value" in n for n in table["notes"])


def test_a_column_that_cannot_split_the_table_is_refused(df):
    assert group_columns(df, TYPES) == ["sex", "diabetes"]
    with pytest.raises(BaselineError):
        make_baseline_table(df, TYPES, group_by="age")


# ---- 4. Labels, rounding, row mode, the DataFrame ----

def test_dictionary_label_and_unit_are_used(df):
    dictionary = {"age": {"label": "Age", "unit": "years"}}
    table = make_baseline_table(df, TYPES, dictionary=dictionary)
    assert table["rows"][0]["Characteristic"] == "Age (years)"


def test_rounding_is_half_up():
    assert _num(56.25) == "56.3" and _num(0.05) == "0.1" and _num(-1.25) == "-1.3"


def test_per_row_mode_counts_every_row(df):
    table = make_baseline_table(df, TYPES, per_patient=False)
    assert table["columns"][1] == "Overall (N=6)"
    assert cell(table, "Male") == "4 (66.7%)"


def test_as_dataframe_keeps_the_column_order(df):
    out = baseline_as_dataframe(make_baseline_table(df, TYPES, group_by="sex"))
    assert list(out.columns) == ["Characteristic", "Overall (N=4)",
                                 "sex: Female (N=2)", "sex: Male (N=2)"]


# ---- 5. The real demo file, checked against plain pandas ----

def test_admissions_demo_file_counts_60_patients():
    data = pd.read_csv("data/synthetic_admissions.csv")
    table = make_baseline_table(data)
    assert table["n_rows_in_file"] == 91 and table["n_patients"] == 60
    # The same mean age, calculated a second, independent way
    first = (data.assign(day=pd.to_datetime(data["admission_date"]))
                 .sort_values("day", kind="stable").groupby("patient_id").head(1))
    assert cell(table, "Mean (SD)") == _num(first["age"].mean()) + " (" + \
        _num(first["age"].std()) + ")"


# ---- 6. The AI tool ----

def test_ai_tool_returns_the_table(df):
    result = run_tool("baseline_table", {"group_by": "sex"}, df, ToolOutputs(), TYPES)
    assert result["n_patients"] == 4
    assert result["columns"][2] == "sex: Female (N=2)"
    assert ["    Mean (SD)", "65.5 (12.2)", "65.0 (7.1)", "66.0 (19.8)"] in result["rows"]


def test_ai_tool_reports_a_bad_group_as_an_error(df):
    result = run_tool("baseline_table", {"group_by": "age"}, df, ToolOutputs(), TYPES)
    assert "error" in result and "cannot split" in result["error"]
