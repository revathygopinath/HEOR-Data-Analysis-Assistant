"""Tests for tools/quality_issues.py (V2 Step 5): why / impact / actions per issue.

The "with" and "without" numbers are checked against a hand calculation.
"""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import llm
from agent.explainer import explain_issue
from agent.tool_registry import ToolOutputs, run_tool
from llm.base import LLMClient, LLMReply
from tools.quality_issues import explain_quality_issues, number_impact

# 6 patients. Planted: age 150 (row 3), sex "Female" when only F/M allowed (row 4),
# row 6 is a copy of row 5, and one missing bmi (row 2).
DF = pd.DataFrame({
    "age": [40, 50, 150, 60, 70, 70],
    "sex": ["F", "M", "M", "Female", "F", "F"],
    "bmi": [22.0, None, 30.0, 26.0, 28.0, 28.0],
})
RANGES = {"age": (0, 120)}
ALLOWED = {"sex": ["F", "M"]}


def issues_by_title():
    return {i["title"]: i for i in explain_quality_issues(DF, ranges=RANGES, allowed=ALLOWED)}


def impact_row(issue, statistic):
    return next(r for r in issue["impact"] if r["statistic"] == statistic)


# ---- 1. The numbers are right (pen and paper) ----

def test_age_150_mean_with_and_without():
    issue = issues_by_title()["age: unexpected value 150 (row 3)"]
    # with:    (40 + 50 + 150 + 60 + 70 + 70) / 6 = 440 / 6 = 73.33
    # without: (40 + 50 + 60 + 70 + 70) / 5       = 290 / 5 = 58.0
    assert impact_row(issue, "mean") == {"statistic": "mean", "with": 73.33, "without": 58.0}
    assert impact_row(issue, "n") == {"statistic": "n", "with": 6, "without": 5}
    # median: 65.0 with (middle of 60 and 70), 60.0 without
    assert impact_row(issue, "median") == {"statistic": "median", "with": 65.0, "without": 60.0}


def test_category_issue_shows_counts_with_and_without():
    # Part A feedback Step 1: "Female" next to allowed "F" is now shown as a
    # spelling variant. "without" = after replacing Female with F.
    issue = issues_by_title()["sex: 'Female' may mean 'F' (1 row)"]
    assert impact_row(issue, "Female n (%)") == {"statistic": "Female n (%)",
                                                 "with": "1 (16.7%)", "without": "0 (0.0%)"}
    # F: 3 of 6 = 50.0% now, 4 of 6 = 66.7% after
    assert impact_row(issue, "F n (%)") == {"statistic": "F n (%)",
                                            "with": "3 (50.0%)", "without": "4 (66.7%)"}


def test_duplicates_show_row_count_and_mean_change():
    issue = issues_by_title()["1 duplicate row (rows 6)"]
    assert impact_row(issue, "rows") == {"statistic": "rows", "with": 6, "without": 5}
    # mean age without row 6: (40 + 50 + 150 + 60 + 70) / 5 = 74.0
    assert impact_row(issue, "mean age")["without"] == 74.0


def test_missing_issue_shows_rows_used():
    issue = issues_by_title()["bmi: 1 missing value (16.7%)"]
    assert issue["impact"] == [{"statistic": "rows used for bmi", "with": 6, "without": 5}]


def test_number_impact_with_empty_column():
    rows = number_impact(pd.Series([None, None]), pd.Series([None]))
    assert rows[0] == {"statistic": "n", "with": 0, "without": 0}


# ---- 2. Why it matters and possible actions ----

def test_why_text_uses_the_real_values():
    issue = issues_by_title()["age: unexpected value 150 (row 3)"]
    assert "above the plausible maximum (120)" in issue["why"]


def test_actions_include_the_four_basic_choices():
    actions = " ".join(issues_by_title()["age: unexpected value 150 (row 3)"]["actions"])
    for word in ("Check the source", "missing", "Exclude", "Keep"):
        assert word in actions


def test_female_gets_a_suggested_replacement():
    actions = issues_by_title()["sex: 'Female' may mean 'F' (1 row)"]["actions"]
    assert "Replace 'Female' with 'F' in 1 row." in actions


def test_issues_are_numbered_and_unexpected_values_come_first():
    issues = explain_quality_issues(DF, ranges=RANGES, allowed=ALLOWED)
    assert [i["id"] for i in issues] == list(range(1, len(issues) + 1))
    assert issues[0]["kind"] == "unexpected value"


def test_no_rules_means_no_unexpected_issues():
    kinds = {i["kind"] for i in explain_quality_issues(DF)}
    assert "unexpected value" not in kinds


def test_explaining_never_changes_the_data():
    before = DF.copy()
    explain_quality_issues(DF, ranges=RANGES, allowed=ALLOWED)
    pd.testing.assert_frame_equal(DF, before)


# ---- 3. The AI only rewords, and its numbers are checked ----

class FakeLLM(LLMClient):
    def __init__(self, text):
        self.text, self.seen = text, None

    def chat(self, messages, tools=None):
        self.seen = (messages, tools)
        return LLMReply(text=self.text)


def test_ai_rewording_with_correct_numbers_passes():
    issue = issues_by_title()["age: unexpected value 150 (row 3)"]
    fake = FakeLLM("Age 150 raises the mean age from 58.0 to 73.33.")
    result = explain_issue(fake, issue)
    assert fake.seen[1] is None                           # no tools for the AI
    assert result.unverified_numbers == []


def test_ai_invented_number_is_flagged():
    issue = issues_by_title()["age: unexpected value 150 (row 3)"]
    result = explain_issue(FakeLLM("The mean age changes by 15.33."), issue)
    assert result.unverified_numbers == ["15.33"]         # the AI did arithmetic


def test_chat_agent_tool_returns_issues():
    dictionary = {"age": {"label": None, "unit": None, "allowed": None, "min": 0.0, "max": 120.0}}
    result = run_tool("explain_quality_issues", {}, DF, ToolOutputs(), dictionary=dictionary)
    assert result["n_issues"] >= 1
    assert result["issues"][0]["title"] == "age: unexpected value 150 (row 3)"


# ---- 4. The Data Quality page shows one card per issue ----

def test_quality_page_shows_issue_cards(monkeypatch):
    monkeypatch.setattr(llm, "get_llm_client",
                        lambda: FakeLLM("Age 150 raises the mean age from 58.0 to 73.33."))
    at = AppTest.from_file("../pages/3_Data_Quality.py")
    at.session_state["dataset"] = DF
    at.session_state["dataset_name"] = "demo.csv"
    at.session_state["data_dictionary"] = ("demo.csv", {
        "age": {"label": None, "unit": None, "allowed": None, "min": 0.0, "max": 120.0}})
    at.run()
    assert not at.exception
    labels = [e.label for e in at.expander]
    assert "Issue 1: age: unexpected value 150 (row 3)" in labels
    at.button(key="explain_issue_1").click().run()
    assert any("58.0 to 73.33" in i.value for i in at.info)
