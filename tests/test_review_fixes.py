"""Fixes from Revu's end-to-end test review (Dec 2026)."""

import pandas as pd
from streamlit.testing.v1 import AppTest


def _start(page, df):
    at = AppTest.from_file(page, default_timeout=30)
    at.session_state["dataset"] = df
    at.session_state["dataset_name"] = "demo.csv"
    return at.run()


def test_empty_pages_mention_csv_or_excel():
    at = AppTest.from_file("../pages/3_Data_Quality.py", default_timeout=30).run()
    assert "CSV or Excel" in at.warning[0].value


def test_outlier_table_only_lists_columns_with_outliers():
    df = pd.DataFrame({"age": [40, 41, 42, 43, 44, 45], "bmi": [25, 26, 27, 28, 29, 250]})
    at = _start("../pages/3_Data_Quality.py", df)
    assert not at.exception
    assert any("Also checked, with no possible outliers: age" in c.value for c in at.caption)


def test_small_group_warning_is_shown_above_the_table():
    df = pd.DataFrame({"age": list(range(40, 64)), "sex": ["M"] * 12 + ["F"] * 11 + ["Female"]})
    at = _start("../pages/4_Group_Comparison.py", df)
    assert not at.exception
    assert any(w.value.startswith("Small group") for w in at.warning)


def test_box_plot_zoom_keeps_outliers_in_the_data():
    df = pd.DataFrame({"bmi": [25, 26, 27, 28, 29, 30, 250], "g": ["a", "b"] * 3 + ["a"]})
    at = AppTest.from_file("../pages/5_Visualizations.py", default_timeout=30)
    at.session_state["dataset"] = df
    at.session_state["dataset_name"] = "demo.csv"
    at.run()
    at.radio(key="chart_type").set_value("Box plot (median, quartiles and outliers)").run()
    at.checkbox(key="chart_zoom").check().run()
    assert not at.exception
    assert "1 possible outlier(s) of bmi are outside this view" in at.info[0].value


def test_ckd_file_says_which_pages_count_patients_and_that_extra_rows_are_copies():
    # synthetic_ckd_patients.csv: 303 rows, 300 patients. Rows 301-303 are exact
    # copies of rows 21-23 (P0021-P0023), and there is no visit date column.
    from pathlib import Path
    df = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "synthetic_ckd_patients.csv")
    at = AppTest.from_file("../pages/3_Data_Quality.py", default_timeout=30)
    at.session_state["dataset"] = df
    at.session_state["dataset_name"] = "synthetic_ckd_patients.csv"
    at.session_state["variable_types"] = ("synthetic_ckd_patients.csv", {"patient_id": "id"})
    at.run()
    assert not at.exception
    warning = next(w.value for w in at.warning if "more than one row" in w.value)
    assert warning.startswith("3 of 300 patients have more than one row (303 rows in total)")
    assert "count each patient once" in warning
    assert "Only this page counts every row" in warning
    assert any("exact copies" in i.value and "entered twice" in i.value for i in at.info)


def _ckd():
    from pathlib import Path
    return pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "synthetic_ckd_patients.csv")


CKD_TYPES = {"patient_id": "id"}


def test_descriptive_page_counts_patients_like_table_1():
    # CKD file: P0022 and P0023 (both diabetes = Yes) are in the file twice.
    # Per row: 130 of 303 say Yes. Per patient: 128 of 300 = 42.7%.
    at = AppTest.from_file("../pages/4_Descriptive_Analysis.py", default_timeout=30)
    at.session_state["dataset"] = _ckd()
    at.session_state["dataset_name"] = "ckd.csv"
    at.session_state["variable_types"] = ("ckd.csv", CKD_TYPES)
    at.run()
    assert not at.exception
    at.selectbox(key="cat_column").set_value("diabetes").run()
    levels = at.dataframe[-1].value.set_index("value")
    assert levels.loc["Yes", "count"] == 128
    assert levels.loc["Yes", "percent"] == 42.7
    assert any("same patients as Table 1" in c.value for c in at.caption)


def test_ai_describe_and_chart_count_patients():
    from agent.tool_registry import ToolOutputs, run_tool
    out = run_tool("describe_dataset", {"columns": ["diabetes"]}, _ckd(), ToolOutputs(),
                   CKD_TYPES)
    assert out["categorical_summary"]["diabetes"]["levels"]["Yes"]["count"] == 128
    assert "each patient is counted once" in out["counting"]
