"""Part B Step 7: the group comparison as an AI tool, an AI explanation and a report section."""

import io
import json
import zipfile

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import llm
from agent.explainer import explain
from agent.tool_registry import ToolOutputs, run_tool
from llm.base import LLMClient, LLMReply
from tools.analysis_package import build_analysis_package
from tools.export import build_word_report, comparison_sections
from tools.report import generate_report


class FakeLLM(LLMClient):
    """Always gives the same text, and remembers what it was sent."""

    def __init__(self, text):
        self.text, self.seen_messages = text, None

    def chat(self, messages, tools=None):
        self.seen_messages = messages
        return LLMReply(text=self.text)


@pytest.fixture
def df():
    # 12 patients: smokers are older (a clear, notable difference)
    return pd.DataFrame({
        "patient_id": [f"P{i}" for i in range(12)],
        "age": [40, 42, 44, 46, 48, 50, 60, 62, 64, 66, 68, 70],
        "smoker": ["No"] * 6 + ["Yes"] * 6,
        "sex": ["Male", "Female"] * 6,
    })


# ---- 1. The AI tool ----
def test_tool_gives_cis_and_smd_but_no_p_values_by_default(df):
    result = run_tool("compare_groups", {"group_by": "smoker"}, df, ToolOutputs())
    assert "error" not in result
    assert result["groups_compared"] == ["No", "Yes"]
    assert result["difference_is"] == "No minus Yes"
    age = result["variables"]["age"]
    assert age["summary"] == "mean" and "45.0 (" in age["per_group"]["No"]
    assert age["smd"] > 0.1                                    # older smokers: notable
    assert "age" in result["notable_smd_above_0.1"]
    assert "p_value" not in json.dumps(result)                 # SMD + CI by default


def test_tool_gives_p_values_only_when_asked(df):
    result = run_tool("compare_groups", {"group_by": "smoker", "include_p_values": True},
                      df, ToolOutputs())
    assert result["variables"]["age"]["test"] == "Welch t-test"
    assert result["variables"]["age"]["p_value"] < 0.05
    assert "test" in result["variables"]["sex (whole variable)"]


def test_category_variable_gets_its_largest_smd(df):
    result = run_tool("compare_groups", {"group_by": "smoker"}, df, ToolOutputs())
    whole = result["variables"]["sex (whole variable)"]
    assert whole["largest_smd_of_its_values"] == 0.0       # same sex mix in both groups
    assert "p_value" not in whole


def test_tool_error_for_a_column_that_cannot_make_groups(df):
    result = run_tool("compare_groups", {"group_by": "age"}, df, ToolOutputs())
    assert "cannot be used to compare groups" in result["error"]   # no crash


# ---- 2. The AI explanation ----
def test_explainer_sends_the_chosen_group_to_the_tool(df):
    fake = FakeLLM("The groups are not balanced on age.")
    result = explain(fake, df, "comparison", tool_inputs={"group_by": "smoker"})
    sent = fake.seen_messages[0]["content"]
    assert '"group_by": "smoker"' in sent and "SMD" in sent
    assert result.unverified_numbers == []


def test_invented_number_in_comparison_explanation_is_flagged(df):
    result = explain(FakeLLM("Smokers are 99.9 years old."), df, "comparison",
                     tool_inputs={"group_by": "smoker"})
    assert "99.9" in result.unverified_numbers


def test_explain_button_on_group_comparison_page(df, monkeypatch):
    monkeypatch.setattr(llm, "get_llm_client",
                        lambda: FakeLLM("The groups differ in age (exploratory)."))
    at = AppTest.from_file("../pages/4_Group_Comparison.py")
    at.session_state["dataset"] = df
    at.session_state["dataset_name"] = "demo.csv"
    at.run()
    at.button(key="explain_comparison").click().run()
    assert not at.exception
    assert "The groups differ in age (exploratory)." in [box.value for box in at.info]


# ---- 3. Reports ----
def test_comparison_sections_hide_p_values_unless_asked(df):
    sections = comparison_sections(df, "smoker")
    assert [s.sheet for s in sections] == ["Group comparison", "Tests and SMD"]
    assert "p-value" not in sections[1].table.columns
    assert "p-value" in comparison_sections(df, "smoker", show_p_values=True)[1].table.columns


def test_pdf_has_the_comparison_only_when_asked(df):
    pypdf = pytest.importorskip("pypdf")

    def text(pdf):
        return " ".join(p.extract_text() for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)

    assert "Balance between groups" not in text(generate_report(df, "demo.csv"))
    with_comparison = text(generate_report(df, "demo.csv", compare_by="smoker"))
    assert "Group comparison by smoker" in with_comparison
    assert "Balance between groups by smoker" in with_comparison


def test_pdf_builds_with_comparison_and_p_values(df):
    pdf = generate_report(df, "demo.csv", compare_by="sex", show_p_values=True)
    assert pdf.startswith(b"%PDF")


def test_word_report_has_the_comparison_tables(df):
    docx = pytest.importorskip("docx")
    data = build_word_report(comparison_sections(df, "smoker"), "demo.csv")
    document = docx.Document(io.BytesIO(data))
    assert len(document.tables) == 2
    assert document.tables[1].rows[0].cells[0].text == "Characteristic"


def test_package_logs_the_comparison(df):
    package = build_analysis_package(df, "demo.csv", compare_by="smoker")
    with zipfile.ZipFile(io.BytesIO(package)) as z:
        log = json.loads(z.read("2_log/analysis_log.json"))
        sheets = pd.ExcelFile(io.BytesIO(z.read("4_results/results.xlsx"))).sheet_names
    assert any("group comparison by smoker" in line for line in log["analyses_run"])
    assert log["group_comparison"]["notable_variables"] == ["age"]
    assert log["group_comparison"]["smd_notable_above"] == 0.1
    assert log["group_comparison"]["tests"] == "not shown (analyst's choice)"
    assert "Group comparison" in sheets and "Tests and SMD" in sheets


def test_package_without_comparison_says_not_run(df):
    with zipfile.ZipFile(io.BytesIO(build_analysis_package(df, "demo.csv"))) as z:
        log = json.loads(z.read("2_log/analysis_log.json"))
    assert log["group_comparison"] == "not run"
    assert len(log["analyses_run"]) == 2


def test_report_page_can_add_a_comparison(df):
    at = AppTest.from_file("../pages/6_Report.py")
    at.session_state["dataset"] = df
    at.session_state["dataset_name"] = "demo.csv"
    at.run()
    assert at.selectbox(key="report_compare_by").value == "No comparison"
    at.selectbox(key="report_compare_by").select("smoker").run()
    assert not at.exception
    assert at.checkbox(key="report_show_p").value is False


def test_tool_gives_differences_for_category_values(df):
    result = run_tool("compare_groups", {"group_by": "smoker"}, df, ToolOutputs())
    # 3 of 6 male in each group -> 0 percentage points difference
    assert result["variables"]["sex = Male"]["difference_percentage_points"].startswith("0.0 (")
