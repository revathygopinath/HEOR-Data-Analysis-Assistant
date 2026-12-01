"""V2 Step 3: SHREE must work on ANY dataset, not only CKD.

We run the whole app on two made-up datasets from different disease areas:
  - synthetic_ckd_patients.csv  (kidney disease)
  - synthetic_t2d_patients.csv  (type 2 diabetes)
They have different column names, units and categories. The same code must
work for both, with no change.
"""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from agent.tool_registry import ToolOutputs, run_tool
from tools.data_quality import assess_data_quality
from tools.profiling import profile_dataset
from tools.report import generate_report
from tools.variable_types import guess_types
from tools.visualization import make_chart
from validation.data_dictionary import check_dictionary, dictionary_to_rules, read_dictionary_file
from validation.file_checks import load_csv

DATA = Path(__file__).resolve().parent.parent / "data"
DATASETS = ["synthetic_ckd_patients.csv", "synthetic_t2d_patients.csv"]
# Each demo dataset has its own example data dictionary (its rules live in a FILE)
DICTIONARIES = {"synthetic_ckd_patients.csv": "synthetic_ckd_dictionary.csv",
                "synthetic_t2d_patients.csv": "synthetic_t2d_dictionary.csv"}


def load(name: str) -> pd.DataFrame:
    path = DATA / name
    return load_csv(path.name, path.read_bytes())      # the same check as the Upload page


def load_dictionary(name: str) -> dict:
    path = DATA / DICTIONARIES[name]
    dictionary, problems = check_dictionary(read_dictionary_file(path.name, path.read_bytes()),
                                            load(name))
    assert problems == [], problems                    # the example files must be clean
    return dictionary


# ---------------------------------------------------------------------------
# The same tests, run once for EACH dataset (pytest "parametrize")
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", DATASETS)
def test_every_ai_tool_works(name):
    df = load(name)
    outputs = ToolOutputs(dataset_name=name)
    for tool in ("profile_dataset", "assess_data_quality", "describe_dataset"):
        result = run_tool(tool, {}, df, outputs)
        assert "error" not in result, result
    result = run_tool("assess_data_quality", {}, df, outputs, dictionary=load_dictionary(name))
    assert "error" not in result and result["unexpected_values_checked"] is True
    report = run_tool("generate_report", {"explanation": "Exploratory test."}, df, outputs,
                      dictionary=load_dictionary(name))
    assert "error" not in report
    assert outputs.report_pdf.startswith(b"%PDF")


@pytest.mark.parametrize("name", DATASETS)
def test_every_suitable_column_can_be_charted(name):
    df = load(name)
    profile = profile_dataset(df)
    for col in profile["numeric_columns"]:
        make_chart(df, "histogram", col)
        make_chart(df, "box", col)
    for col in profile["categorical_columns"]:
        make_chart(df, "bar", col)


@pytest.mark.parametrize("name", DATASETS)
@pytest.mark.parametrize("page", ["3_Data_Dictionary", "3_Data_Quality", "4_Descriptive_Analysis",
                                  "5_Visualizations", "6_Report"])
@pytest.mark.parametrize("with_dictionary", [False, True])
def test_every_page_opens(name, page, with_dictionary):
    at = AppTest.from_file(f"../pages/{page}.py")
    at.session_state["dataset"] = load(name)
    at.session_state["dataset_name"] = name
    if with_dictionary:
        at.session_state["data_dictionary"] = (name, load_dictionary(name))
    at.run(timeout=30)
    assert not at.exception


@pytest.mark.parametrize("name", DATASETS)
def test_tools_never_change_the_data(name):
    df = load(name)
    before = df.copy()
    profile_dataset(df)
    assess_data_quality(df)
    generate_report(df, name)
    pd.testing.assert_frame_equal(df, before)


# ---------------------------------------------------------------------------
# Known facts about the diabetes file (we planted them on purpose)
# ---------------------------------------------------------------------------

def test_diabetes_tricky_types_are_guessed():
    types = {c: r["type"] for c, r in guess_types(load(DATASETS[1])).items()}
    assert types["subject_id"] == "id"
    assert types["insulin_use"] == "binary"          # 0/1 numbers
    assert types["diagnosis_date"] == "date"         # text dates
    # treatment_line 1/2/3 LOOKS like a number. Only a human knows it is a
    # category, so the user must change it on the Variable Setup page.
    assert types["treatment_line"] == "numerical"


def test_diabetes_planted_problems_are_found():
    q = assess_data_quality(load(DATASETS[1]))
    assert q["duplicates"]["count"] == 2
    assert q["missing_values"]["hba1c_percent"]["count"] == 12
    assert 4 in q["outliers"]["bmi"]["row_numbers"]            # BMI 250 (row 4)
    assert 9 in q["outliers"]["hba1c_percent"]["row_numbers"]  # HbA1c 58 (wrong unit)
    assert q["unexpected_checked"] is False                    # no rules given yet


def test_treatment_line_as_category_after_user_confirms():
    df = load(DATASETS[1])
    result = run_tool("describe_dataset", {"columns": ["treatment_line"]}, df, ToolOutputs(),
                      variable_types={"treatment_line": "categorical"})
    assert "treatment_line" in result["categorical_summary"]
    assert result["numeric_summary"] == {}


def test_diabetes_dictionary_finds_the_planted_problems():
    df = load(DATASETS[1])
    ranges, allowed = dictionary_to_rules(load_dictionary(DATASETS[1]))
    q = assess_data_quality(df, ranges=ranges, allowed=allowed)
    found = {(p["column"], p["row_number"], p["value"]) for p in q["unexpected_values"]}
    assert found == {
        ("bmi", 4, 250.0),                  # impossible BMI
        ("hba1c_percent", 9, 58.0),         # HbA1c in the wrong unit
        ("gender", 16, "Female"),           # "Female" instead of "F"
    }


def test_no_disease_rules_left_in_the_code():
    """Without a dictionary, NO dataset gets unexpected-value flags:
    the app has no hidden rules for any disease."""
    for name in DATASETS:
        q = assess_data_quality(load(name))
        assert q["unexpected_checked"] is False
        assert q["unexpected_values"] == []
