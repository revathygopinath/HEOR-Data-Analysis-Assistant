"""V2 Step 2b: every tool uses the variable types the user confirmed.

Example data: stage is coded 1-5 (numbers), sex is coded 0/1.
pandas stores both as numbers. Only the confirmed types tell us they are groups.
"""

import pandas as pd
import pytest

from agent.agent import HEORAgent
from agent.tool_registry import ToolOutputs, run_tool
from tools.data_quality import check_outliers
from tools.descriptive_stats import describe_dataset
from tools.profiling import profile_dataset
from tools.report import generate_report
from tools.visualization import ChartError, make_chart

DF = pd.DataFrame({
    "record_no": [101, 102, 103, 104, 105, 106, 107, 999],    # an ID stored as numbers
    "age": [50, 55, 60, 62, 65, 70, 72, 75],
    "stage": [1, 2, 2, 3, 3, 3, 4, 5],                       # a category coded as numbers
    "sex": [0, 1, 0, 1, 1, 0, 1, 0],                         # binary coded 0/1
})
CONFIRMED = {"record_no": "id", "age": "numerical", "stage": "categorical", "sex": "binary"}


def test_without_confirmation_python_guesses_are_used():
    p = profile_dataset(DF)
    assert p["types_source"] == "guessed by Python"
    assert "stage" in p["numeric_columns"]          # Python cannot know stage is a group
    assert "sex" in p["categorical_columns"]        # 0/1 is guessed as binary


def test_profile_uses_confirmed_types():
    p = profile_dataset(DF, variable_types=CONFIRMED)
    assert p["types_source"] == "confirmed by the user"
    assert p["numeric_columns"] == ["age"]
    assert p["categorical_columns"] == ["stage", "sex"]
    assert p["id_columns"] == ["record_no"]


def test_describe_counts_stage_instead_of_averaging_it():
    stats = describe_dataset(DF, CONFIRMED)
    assert list(stats["numeric_summary"]) == ["age"]                  # no "mean stage"
    assert stats["categorical_summary"]["stage"]["levels"]["3"]["count"] == 3
    assert stats["categorical_summary"]["sex"]["levels"]["1"]["percent"] == 50.0


def test_id_numbers_are_not_checked_for_outliers():
    # 999 would be an "outlier" if record_no were treated as a measurement
    assert "record_no" in check_outliers(DF, {"record_no": "numerical"})
    assert "record_no" not in check_outliers(DF, CONFIRMED)


def test_charts_follow_confirmed_types():
    make_chart(DF, "bar", "stage", variable_types=CONFIRMED)           # works now
    make_chart(DF, "box", "age", group_by="stage", variable_types=CONFIRMED)
    with pytest.raises(ChartError, match="categorical"):
        make_chart(DF, "histogram", "stage", variable_types=CONFIRMED)
    with pytest.raises(ChartError, match="id"):
        make_chart(DF, "bar", "record_no", variable_types=CONFIRMED)


def test_ai_tool_results_use_confirmed_types():
    result = run_tool("describe_dataset", {}, DF, ToolOutputs(), CONFIRMED)
    assert list(result["numeric_summary"]) == ["age"]
    assert set(result["categorical_summary"]) == {"stage", "sex"}


def test_ai_is_told_the_confirmed_types():
    agent = HEORAgent(llm=None, df=DF, variable_types=CONFIRMED)   # no AI call is made
    assert "stage: categorical" in agent.system_prompt
    assert "record_no: id" in agent.system_prompt


def test_report_builds_with_confirmed_types():
    pdf = generate_report(DF, "demo.csv", variable_types=CONFIRMED)
    assert pdf.startswith(b"%PDF")


def test_tools_never_change_the_data():
    before = DF.copy()
    profile_dataset(DF, variable_types=CONFIRMED)
    describe_dataset(DF, CONFIRMED)
    check_outliers(DF, CONFIRMED)
    pd.testing.assert_frame_equal(DF, before)
