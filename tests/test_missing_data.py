"""Tests for Part B Step 2: the missing-data section (same patients as Table 1).

6 ROWS, 4 PATIENTS. Every expected number was worked out by hand.

  patient  visit_date   age  sex     diabetes  egfr     bmi
  P1       2021-03-01   50   Male    Yes       40       25     <- later visit
  P1       2021-01-01   52   Male    Yes       (empty)  24     <- P1 baseline
  P2       2021-02-01   60   Female  No        50       (empty)
  P3       2021-02-01   70   Female  No        (empty)  (empty)
  P4       2021-05-01   80   Male    No        60       30     <- P4 baseline
  P4       2021-06-01   81   Male    No        (empty)  31     <- later visit

Baseline patients: P1, P2, P3, P4
  egfr missing: P1, P3 = 2 of 4 = 50.0%   (per ROW it would be 3 of 6)
  bmi missing:  P2, P3 = 2 of 4 = 50.0%
  complete data (a value in every variable): only P4 = 1 of 4 = 25.0%
  by diabetes: No = P2, P3, P4 (N=3): egfr missing P3 = 1 (33.3%); complete P4 = 1 (33.3%)
               Yes = P1 (N=1):          egfr missing P1 = 1 (100.0%); complete 0 (0.0%)
"""

import io

import pandas as pd
import pytest

from agent.tool_registry import ToolOutputs, run_tool
from tools.baseline_table import BaselineError
from tools.missing_data import HANDLING_STATEMENT, missing_as_dataframe, missing_data_summary
from tools.report import generate_report

TYPES = {"patient_id": "id", "visit_date": "date", "age": "numerical",
         "sex": "categorical", "diabetes": "binary", "egfr": "numerical", "bmi": "numerical"}
NAN = None


@pytest.fixture
def df():
    return pd.DataFrame({
        "patient_id": ["P1", "P1", "P2", "P3", "P4", "P4"],
        "visit_date": ["2021-03-01", "2021-01-01", "2021-02-01", "2021-02-01",
                       "2021-05-01", "2021-06-01"],
        "age": [50, 52, 60, 70, 80, 81],
        "sex": ["Male", "Male", "Female", "Female", "Male", "Male"],
        "diabetes": ["Yes", "Yes", "No", "No", "No", "No"],
        "egfr": [40, NAN, 50, NAN, 60, NAN],
        "bmi": [25, 24, NAN, NAN, 30, 31],
    })


def row(summary, variable):
    return next(r for r in summary["rows"] if r["Variable"] == variable)


def detail(summary, variable):
    return next(v for v in summary["variables"] if v["variable"] == variable)


# ---- 1. Overall numbers (hand-checked, see the top of this file) ----

def test_missing_is_counted_per_patient_not_per_row(df):
    m = missing_data_summary(df, TYPES)
    assert m["columns"] == ["Variable", "Overall (N=4)"]
    assert row(m, "egfr")["Overall (N=4)"] == "2 (50.0%)"        # per row: 3 of 6
    assert row(m, "bmi")["Overall (N=4)"] == "2 (50.0%)"
    assert row(m, "age")["Overall (N=4)"] == "0 (0.0%)"          # checked, nothing missing
    assert detail(m, "egfr") == {"variable": "egfr", "missing": 2, "percent": 50.0,
                                 "by_group": {}}


def test_ids_and_dates_are_not_listed(df):
    m = missing_data_summary(df, TYPES)
    assert [v["variable"] for v in m["variables"]] == ["age", "sex", "diabetes", "egfr", "bmi"]


def test_complete_data_row(df):
    m = missing_data_summary(df, TYPES)
    assert m["complete"]["n"] == 1 and m["complete"]["percent"] == 25.0       # only P4
    assert row(m, "Complete data (all 5 variables)")["Overall (N=4)"] == "1 (25.0%)"


def test_handling_statement_says_no_imputation(df):
    m = missing_data_summary(df, TYPES)
    assert m["handling_statement"] == HANDLING_STATEMENT
    assert "no imputation" in HANDLING_STATEMENT and "available-case" in HANDLING_STATEMENT


def test_the_uploaded_data_is_not_changed(df):
    before = df.copy()
    missing_data_summary(df, TYPES, group_by="diabetes")
    pd.testing.assert_frame_equal(df, before)


# ---- 2. By group ----

def test_split_by_group(df):
    m = missing_data_summary(df, TYPES, group_by="diabetes")
    assert m["columns"] == ["Variable", "Overall (N=4)", "diabetes: No (N=3)",
                            "diabetes: Yes (N=1)"]
    assert row(m, "egfr")["diabetes: No (N=3)"] == "1 (33.3%)"
    assert row(m, "egfr")["diabetes: Yes (N=1)"] == "1 (100.0%)"
    assert detail(m, "egfr")["by_group"] == {"No": {"missing": 1, "percent": 33.3},
                                             "Yes": {"missing": 1, "percent": 100.0}}
    assert m["complete"]["by_group"] == {"No": {"n": 1, "percent": 33.3},
                                         "Yes": {"n": 0, "percent": 0.0}}
    # the group column itself is not a row (it splits the table)
    assert "diabetes" not in [r["Variable"] for r in m["rows"]]


def test_a_column_that_cannot_split_is_refused(df):
    with pytest.raises(BaselineError):
        missing_data_summary(df, TYPES, group_by="age")


# ---- 3. The flags (rules: 20% or more missing; gap of 10+ points, groups of 10+) ----

def test_high_missing_is_flagged(df):
    flags = missing_data_summary(df, TYPES)["flags"]
    assert len(flags) == 2
    assert flags[0].startswith("egfr: 2 of 4 patients (50.0%) have no value")


def test_no_flag_below_20_percent():
    data = pd.DataFrame({"x": [1.0] * 9 + [None] * 2})     # 2 of 11 = 18.2%
    assert missing_data_summary(data, {"x": "numerical"})["flags"] == []


def group_data(n_missing_in_b: int, size_b: int) -> pd.DataFrame:
    """Group A: 10 patients, none missing. Group B: size_b patients, n_missing_in_b missing."""
    a = [("A", 1.0)] * 10
    b = [("B", None)] * n_missing_in_b + [("B", 1.0)] * (size_b - n_missing_in_b)
    return pd.DataFrame(a + b, columns=["arm", "lab"])


GROUP_TYPES_ = {"arm": "categorical", "lab": "numerical"}


def test_gap_between_groups_is_flagged():
    m = missing_data_summary(group_data(2, 10), GROUP_TYPES_, group_by="arm")   # 0% vs 20%
    gap_flags = [f for f in m["flags"] if "missing more often" in f]
    assert gap_flags == ["lab is missing more often for arm = B (20.0%) than for arm = A "
                         "(0.0%), a gap of 20.0 percentage points (10 or more). A comparison "
                         "of lab between these groups could be unfair. Please review."]


def test_no_gap_flag_for_small_groups():
    m = missing_data_summary(group_data(3, 9), GROUP_TYPES_, group_by="arm")    # B has 9 patients
    assert not [f for f in m["flags"] if "missing more often" in f]


def test_no_gap_flag_below_10_points():
    m = missing_data_summary(group_data(1, 20), GROUP_TYPES_, group_by="arm")   # 0% vs 5%
    assert not [f for f in m["flags"] if "missing more often" in f]


# ---- 4. Notes, DataFrame, the AI tool, the PDF ----

def test_note_when_nothing_is_missing():
    data = pd.DataFrame({"x": [1, 2, 3]})
    m = missing_data_summary(data, {"x": "numerical"})
    assert "No missing values in the analysed variables." in m["notes"]


def test_as_dataframe_keeps_the_column_order(df):
    out = missing_as_dataframe(missing_data_summary(df, TYPES, group_by="sex"))
    assert list(out.columns) == ["Variable", "Overall (N=4)", "sex: Female (N=2)",
                                 "sex: Male (N=2)"]


def test_ai_tool_sends_only_variables_with_missing_values(df):
    result = run_tool("missing_data_summary", {}, df, ToolOutputs(), TYPES)
    assert [v["variable"] for v in result["missing_by_variable"]] == ["egfr", "bmi"]
    assert result["n_variables_checked"] == 5
    assert result["complete_data"]["n"] == 1
    assert "no imputation" in result["how_missing_data_were_handled"]


def test_ai_tool_reports_a_bad_group_as_an_error(df):
    result = run_tool("missing_data_summary", {"group_by": "age"}, df, ToolOutputs(), TYPES)
    assert "error" in result


def test_report_has_the_missing_data_section(df):
    pypdf = pytest.importorskip("pypdf")
    pdf = generate_report(df, "demo.csv", variable_types=TYPES)
    text = " ".join(p.extract_text() for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)
    assert "Missing data" in text and "How missing data were handled" in text
    assert "Complete data (all 5 variables)" in text
