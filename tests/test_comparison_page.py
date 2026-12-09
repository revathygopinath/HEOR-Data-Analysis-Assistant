"""Test the Group Comparison page (Part B Step 5) with Streamlit's AppTest."""

import pandas as pd
from streamlit.testing.v1 import AppTest

PAGE = "../pages/4_Group_Comparison.py"


def test_page_without_data_shows_warning():
    at = AppTest.from_file(PAGE).run()
    assert "upload a CSV" in at.warning[0].value


def test_page_shows_the_comparison_and_can_switch_group():
    at = AppTest.from_file(PAGE)
    at.session_state["dataset"] = pd.DataFrame({
        "age": [40, 50, 60, 70],
        "sex": ["Male", "Female", "Female", "Male"],
        "diabetes": ["Yes", "No", "Yes", "No"],
    })
    at.session_state["dataset_name"] = "demo.csv"
    at.run()

    assert not at.exception
    table = at.dataframe[0].value
    assert list(table.columns) == ["Characteristic", "Method", "Overall (N=4)",
                                   "sex: Female (N=2)", "sex: Male (N=2)"]
    # Female ages 50, 60: mean 55, SD 7.07, t(1 df) = 12.71 -> 55 +/- 63.5
    assert "55.0 (-8.5 to 118.5)" in table["sex: Female (N=2)"].values
    at.selectbox(key="compare_group").select("diabetes").run()
    assert "diabetes: Yes (N=2)" in at.dataframe[0].value.columns
    assert len(at.get("download_button")) == 1


def test_page_without_group_columns_says_so():
    at = AppTest.from_file(PAGE)
    at.session_state["dataset"] = pd.DataFrame({"age": [40, 50, 60]})
    at.session_state["dataset_name"] = "demo.csv"
    at.run()
    assert not at.exception and "no groups to compare" in at.info[0].value


def test_tests_table_flags_notable_differences_and_hides_p_values():
    """Part B Step 6: group A is 20 years younger than B -> SMD far above 0.1."""
    at = AppTest.from_file(PAGE)
    at.session_state["dataset"] = pd.DataFrame({
        "arm": ["A"] * 10 + ["B"] * 10,
        "age": list(range(40, 50)) + list(range(60, 70)),
    })
    at.session_state["dataset_name"] = "demo.csv"
    at.run()

    assert not at.exception
    tests = at.dataframe[1].value
    assert "p-value" not in tests.columns            # default: SMD + CI only (settings.py)
    assert "SMD" in tests.columns
    assert any("Notable differences" in w.value and "age" in w.value for w in at.warning)
    at.checkbox(key="show_p_values").check().run()
    assert "p-value" in at.dataframe[1].value.columns
