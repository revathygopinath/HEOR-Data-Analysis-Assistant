"""Tests for V2 Step 6: the analysis copy (original + approved changes).

The most important test: the ORIGINAL data is never changed.
"""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from agent.tool_registry import ToolOutputs, run_tool
from tools.analysis_copy import (ChangeError, apply_changes, compare_rows, describe_change,
                                 make_change)
from tools.descriptive_stats import summarize_numeric
from tools.quality_issues import explain_quality_issues

DF = pd.DataFrame({
    "age": [40, 50, 150, 60, 70, 70],
    "sex": ["F", "M", "M", "Female", "F", "F"],
})

SET_MISSING = make_change("set_missing", [3], "age", issue="age 150")
EXCLUDE = make_change("exclude_rows", [6], issue="duplicate")
REPLACE = make_change("replace_value", [4], "sex", new_value="F", issue="Female")


# ---- 1. Each kind of change ----

def test_set_missing():
    copy = apply_changes(DF, [SET_MISSING])
    assert pd.isna(copy.loc[2, "age"])
    # mean age without the 150: (40 + 50 + 60 + 70 + 70) / 5 = 58.0
    assert summarize_numeric(copy)["age"]["mean"] == 58.0


def test_exclude_keeps_row_numbers():
    copy = apply_changes(DF, [EXCLUDE])
    assert len(copy) == 5
    assert 5 not in copy.index           # row 6 (index 5) is gone ...
    assert copy.loc[3, "sex"] == "Female"  # ... and row 4 is still row 4


def test_replace_value():
    copy = apply_changes(DF, [REPLACE])
    assert copy.loc[3, "sex"] == "F"


def test_changes_are_applied_in_order():
    copy = apply_changes(DF, [SET_MISSING, EXCLUDE, REPLACE])
    assert len(copy) == 5 and pd.isna(copy.loc[2, "age"]) and copy.loc[3, "sex"] == "F"


# ---- 2. Safety ----

def test_original_is_never_changed():
    before = DF.copy()
    apply_changes(DF, [SET_MISSING, EXCLUDE, REPLACE])
    pd.testing.assert_frame_equal(DF, before)


def test_no_changes_gives_an_identical_copy():
    pd.testing.assert_frame_equal(apply_changes(DF, []), DF)


def test_bad_row_is_rejected():
    with pytest.raises(ChangeError):
        apply_changes(DF, [make_change("exclude_rows", [99])])


def test_bad_column_is_rejected():
    with pytest.raises(ChangeError):
        apply_changes(DF, [make_change("set_missing", [1], "weight")])


# ---- 3. Words and before / after table ----

def test_describe_change():
    assert describe_change(SET_MISSING) == "Set age to missing in row 3."
    assert describe_change(EXCLUDE) == "Excluded row 6 from the analysis."
    assert describe_change(REPLACE) == "Replaced sex with 'F' in row 4."


def test_compare_rows_shows_only_what_changed():
    changes = [SET_MISSING, EXCLUDE]
    table = compare_rows(DF, apply_changes(DF, changes), changes)
    assert table.to_dict("records") == [
        {"row": 3, "column": "age", "original": "150", "analysis copy": "(missing)"},
        {"row": 6, "column": "(whole row)", "original": "kept", "analysis copy": "excluded"},
    ]


# ---- 4. Issue cards offer ready-made changes ----

def test_issue_cards_carry_the_matching_changes():
    issues = explain_quality_issues(DF, ranges={"age": (0, 120)}, allowed={"sex": ["F", "M"]})
    age = next(i for i in issues if i["title"] == "age: unexpected value 150 (row 3)")
    kinds = {c["action"] for c in age["changes"].values()}
    assert kinds == {"set_missing", "exclude_rows"}
    # Part A feedback Step 1: "Female" next to "F" is now a spelling-variants card
    sex = next(i for i in issues if i["title"] == "sex: 'Female' may mean 'F' (1 row)")
    assert REPLACE["new_value"] in [c["new_value"] for c in sex["changes"].values()]


def test_applied_issue_disappears_from_the_copy():
    issues = explain_quality_issues(DF, ranges={"age": (0, 120)})
    change = next(c for c in issues[0]["changes"].values() if c["action"] == "set_missing")
    after = explain_quality_issues(apply_changes(DF, [change]), ranges={"age": (0, 120)})
    assert not any(i["kind"] == "unexpected value" for i in after)


def test_ai_is_told_about_the_analysis_copy():
    outputs = ToolOutputs(data_changes=[SET_MISSING])
    result = run_tool("profile_dataset", {}, apply_changes(DF, [SET_MISSING]), outputs)
    assert result["data_version"].startswith("analysis copy with 1 approved change")


# ---- 5. The pages ----

def load(page, changes=()):
    at = AppTest.from_file(page)
    at.session_state["dataset"] = DF
    at.session_state["dataset_name"] = "demo.csv"
    at.session_state["data_dictionary"] = ("demo.csv", {
        "age": {"label": None, "unit": None, "allowed": None, "min": 0.0, "max": 120.0}})
    if changes:
        at.session_state["data_changes"] = ("demo.csv", list(changes))
    return at


def test_apply_button_on_quality_page():
    at = load("../pages/3_Data_Quality.py").run()
    at.button(key="apply_1_1").click().run()       # issue 1 = age 150, action 1 = set missing
    name, changes = at.session_state["data_changes"]
    assert changes[0]["action"] == "set_missing" and changes[0]["rows"] == [3]
    assert "analysis copy" in " ".join(c.value for c in at.caption)
    assert at.session_state["dataset"].loc[2, "age"] == 150      # the ORIGINAL is untouched


def test_changes_page_undo_and_reset():
    at = load("../pages/3_Data_Quality_Changes.py", [SET_MISSING, EXCLUDE]).run()
    assert not at.exception
    assert [m.value for m in at.metric] == ["6", "5", "2"]
    at.button[0].click().run()                     # Undo last change
    assert [m.value for m in at.metric] == ["6", "6", "1"]
    at.button[1].click().run()                     # Reset to original data
    assert [m.value for m in at.metric] == ["6", "6", "0"]


def test_report_page_works_with_changes():
    at = load("../pages/6_Report.py", [SET_MISSING]).run(timeout=30)
    assert not at.exception


def test_changes_belong_to_one_dataset():
    at = load("../pages/3_Data_Quality_Changes.py", [SET_MISSING])
    at.session_state["dataset_name"] = "another_file.csv"   # a new upload
    at.run()
    assert [m.value for m in at.metric][-1] == "0"
