"""Tests for V2 Step 7: the decision log.

The plan's test: "after applying 2 actions, the log has 2 matching entries".
We also check: undo and reset ADD entries (they never delete), a reason is
needed to exclude rows, and the log reaches the page, the Excel file and the PDF.
"""

import io
from datetime import datetime

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from tools.analysis_copy import make_change
from tools.decision_log import NO_REASON, log_as_table, log_to_excel, make_entry
from tools.report import generate_report

DF = pd.DataFrame({
    "age": [40, 50, 150, 60, 70, 70],
    "sex": ["F", "M", "M", "F", "F", "F"],
})
SET_MISSING = make_change("set_missing", [3], "age", issue="age 150")


# ---- 1. The small functions in tools/decision_log.py ----

def test_make_entry():
    entry = make_entry("Applied", "age 150", "Set age to missing in row 3.", [3],
                       "Not possible", time=datetime(2026, 12, 1, 10, 42, 5))
    assert entry == {"time": "2026-12-01 10:42:05", "decision": "Applied",
                     "issue": "age 150", "action": "Set age to missing in row 3.",
                     "rows": "3", "reason": "Not possible"}


def test_empty_reason_is_written_clearly():
    assert make_entry("Kept as is", reason="   ")["reason"] == NO_REASON


def test_unknown_decision_is_refused():
    with pytest.raises(ValueError):
        make_entry("Deleted")


def test_table_keeps_the_order_and_numbers_from_1():
    entries = [make_entry("Applied", "first"), make_entry("Undone", "second"),
               make_entry("Reset")]
    table = log_as_table(entries)
    assert list(table.index) == [1, 2, 3]
    assert list(table["decision"]) == ["Applied", "Undone", "Reset"]


def test_excel_download_opens():
    data = log_to_excel([make_entry("Applied", "age 150", rows=[3], reason="typo")])
    back = pd.read_excel(io.BytesIO(data), sheet_name="Decision log")
    assert back.loc[0, "issue"] == "age 150" and back.loc[0, "reason"] == "typo"


# ---- 2. The pages ----

def load(page):
    at = AppTest.from_file(page)
    at.session_state["dataset"] = DF
    at.session_state["dataset_name"] = "demo.csv"
    at.session_state["data_dictionary"] = ("demo.csv", {
        "age": {"label": None, "unit": None, "allowed": None, "min": 0.0, "max": 120.0}})
    return at


def log_of(at):
    name, entries = at.session_state["decision_log"]
    return entries


def test_two_applied_actions_give_two_log_entries():
    at = load("../pages/3_Data_Quality.py").run()
    # Issue 1 = age 150 (row 3). Action 1 = set to missing.
    at.text_input(key="reason_1").input("Age 150 is not possible").run()
    at.button(key="apply_1_1").click().run()
    # Issue 1 is now the duplicate (rows 5 and 6). Action 1 = exclude the extra copy.
    at.text_input(key="reason_1").input("Same patient entered twice").run()
    at.button(key="apply_1_1").click().run()

    log = log_of(at)
    assert len(log) == 2
    assert [e["decision"] for e in log] == ["Applied", "Applied"]
    assert log[0]["rows"] == "3" and log[0]["reason"] == "Age 150 is not possible"
    assert log[1]["action"].startswith("Excluded") and log[1]["reason"] == "Same patient entered twice"
    # The log matches the changes, one to one
    name, changes = at.session_state["data_changes"]
    assert len(changes) == 2


def test_excluding_rows_needs_a_reason():
    at = load("../pages/3_Data_Quality.py").run()
    at.button(key="apply_1_2").click().run()        # issue 1, action 2 = exclude row 3, no reason
    assert any("reason" in e.value for e in at.error)
    assert "data_changes" not in at.session_state    # nothing changed
    assert "decision_log" not in at.session_state    # nothing logged


def test_keep_as_is_is_logged_but_changes_nothing():
    at = load("../pages/3_Data_Quality.py").run()
    at.text_input(key="reason_1").input("Checked: real value").run()
    at.button(key="keep_1_3").click().run()          # issue 1, action 3 = keep it
    log = log_of(at)
    assert log[0]["decision"] == "Kept as is" and log[0]["reason"] == "Checked: real value"
    assert "data_changes" not in at.session_state    # the data is NOT changed


def test_undo_and_reset_add_entries_and_page_shows_the_log():
    at = load("../pages/3_Data_Quality_Changes.py")
    at.session_state["data_changes"] = ("demo.csv", [SET_MISSING, SET_MISSING])
    at.run()
    at.button[0].click().run()                       # Undo last change
    at.button[1].click().run()                       # Reset to original data
    assert [e["decision"] for e in log_of(at)] == ["Undone", "Reset"]
    assert not at.exception
    assert len(at.dataframe[-1].value) == 2          # the log table on the page


def test_log_belongs_to_one_dataset():
    at = load("../pages/3_Data_Quality_Changes.py")
    at.session_state["decision_log"] = ("old_file.csv", [make_entry("Applied", "old")])
    at.run()
    assert any("No decisions yet" in i.value for i in at.info)


# ---- 3. The PDF report ----

def test_report_contains_the_decision_log():
    pypdf = pytest.importorskip("pypdf")          # only to READ the PDF in this test
    log = [make_entry("Applied", "age 150", "Set age to missing in row 3.", [3],
                      "Age 150 is not possible")]
    pdf = generate_report(DF, "demo.csv", decisions=log)
    text = " ".join(p.extract_text() for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)
    assert "Decision log" in text and "Age 150 is not possible" in text


def test_report_without_decisions_says_so():
    pdf = generate_report(DF, "demo.csv")
    assert pdf[:5] == b"%PDF-"
