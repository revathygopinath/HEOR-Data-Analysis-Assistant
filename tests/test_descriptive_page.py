"""Test the Descriptive Analysis page with Streamlit's AppTest (no browser needed)."""

import pandas as pd
from streamlit.testing.v1 import AppTest

PAGE = "../pages/4_Descriptive_Analysis.py"


def test_page_without_data_shows_warning():
    at = AppTest.from_file(PAGE).run()
    assert "upload a CSV" in at.warning[0].value


def test_page_shows_tables_and_category_counts():
    df = pd.DataFrame({
        "age": [40, 50, 60, None],
        "sex": ["Male", "Female", "Female", "Female"],
    })
    at = AppTest.from_file(PAGE)
    at.session_state["dataset"] = df
    at.session_state["dataset_name"] = "demo.csv"
    at.run()

    assert not at.exception
    assert len(at.dataframe) == 4                 # baseline, missing data, numbers, categories
    missing = at.dataframe[1].value               # Part B Step 2
    assert missing.set_index("Variable").loc["age", "Overall (N=4)"] == "1 (25.0%)"
    numbers = at.dataframe[2].value
    assert numbers.loc["age", "mean"] == 50.0     # (40 + 50 + 60) / 3, empty cell left out
    counts = at.dataframe[3].value
    assert counts.set_index("value").loc["Female", "count"] == 3


def test_table1_counts_patients_and_can_be_split():
    """Part B Step 1: 3 rows but 2 patients. Table 1 counts each patient once."""
    df = pd.DataFrame({
        "patient_id": ["P1", "P1", "P2"],
        "visit_date": ["2021-05-01", "2021-01-01", "2021-02-01"],
        "age": [41, 40, 60],
        "sex": ["Male", "Male", "Female"],
    })
    at = AppTest.from_file(PAGE)
    at.session_state["dataset"] = df
    at.session_state["dataset_name"] = "visits.csv"
    at.run()

    assert not at.exception
    table1 = at.dataframe[0].value
    assert list(table1.columns) == ["Characteristic", "Overall (N=2)"]
    assert "50.0 (14.1)" in table1["Overall (N=2)"].values      # ages 40 and 60 (first visits)
    at.selectbox(key="baseline_group").select("sex").run()
    assert list(at.dataframe[0].value.columns) == ["Characteristic", "Overall (N=2)",
                                                   "sex: Female (N=1)", "sex: Male (N=1)"]


def test_missing_data_section_shows_flag_and_handling_statement():
    """Part B Step 2: 2 of 4 patients have no eGFR (50%), so a yellow flag appears."""
    df = pd.DataFrame({"age": [40, 50, 60, 70], "egfr": [30.0, None, None, 45.0]})
    at = AppTest.from_file(PAGE)
    at.session_state["dataset"] = df
    at.session_state["dataset_name"] = "missing.csv"
    at.run()

    assert not at.exception
    assert any("egfr: 2 of 4 patients (50.0%)" in w.value for w in at.warning)
    assert any("no imputation" in i.value for i in at.info)


def test_tables_can_be_downloaded_as_excel_and_word():
    """Part B Step 3: CSV x2 (Steps 1, 2) + Excel + Word."""
    at = AppTest.from_file(PAGE)
    at.session_state["dataset"] = pd.DataFrame({"age": [40, 50], "sex": ["Male", "Female"]})
    at.session_state["dataset_name"] = "demo.csv"
    at.run()

    assert not at.exception
    assert len(at.get("download_button")) == 4
