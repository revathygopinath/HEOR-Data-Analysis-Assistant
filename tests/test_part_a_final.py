"""V2 Step 8: the final checks for Part A (data upload and quality approval).

These tests follow ONE small story from start to end, on the 10 made-up
patients in data/validation_known_answers.csv (answers worked out by hand):

  - row 6 has age 150 (impossible)      -> found, explained, fixed in a COPY
  - row 10 is a copy of row 2           -> found, explained, excluded in a COPY
  - the ORIGINAL data never changes     -> checked with a "fingerprint"
  - every decision is in the log and in the report
  - the AI has no tool that can change the data

Hand-worked answers (ages: 40, 50, 60, 70, 80, 150, 55, 65, 30, 50):
  all 10 rows:                   650 / 10 = 65.0
  without row 6 (age 150):       500 / 9  = 55.56
  without row 10 (duplicate):    600 / 9  = 66.67
  without rows 6 and 10:         450 / 8  = 56.25
"""

import io
from pathlib import Path

import pandas as pd
import pytest

from agent.tool_registry import TOOLS, ToolOutputs, run_tool
from tools.analysis_copy import apply_changes
from tools.decision_log import make_entry
from tools.descriptive_stats import summarize_numeric
from tools.quality_issues import explain_quality_issues
from tools.report import LIMITATIONS, generate_report

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "validation_known_answers.csv"
RULES = {"ranges": {"age": (0, 120)}}


@pytest.fixture
def df():
    return pd.read_csv(DATA_FILE)


def fingerprint(df: pd.DataFrame) -> int:
    """One number made from every cell. If ONE cell changes, the number changes."""
    return int(pd.util.hash_pandas_object(df, index=True).sum())


def issue_of_kind(issues, kind):
    return next(i for i in issues if i["kind"] == kind)


# ---- 1. The age-150 example ----

def test_age_150_is_found_with_its_effect(df):
    issue = issue_of_kind(explain_quality_issues(df, ranges=RULES["ranges"]), "unexpected value")
    assert issue["row_numbers"] == [6]
    impact = {row["statistic"]: (row["with"], row["without"]) for row in issue["impact"]}
    assert impact["mean"] == (65.0, 55.56)          # hand answers above
    assert impact["n"] == (10, 9)


def test_age_150_set_to_missing_in_the_copy(df):
    issue = issue_of_kind(explain_quality_issues(df, ranges=RULES["ranges"]), "unexpected value")
    change = next(c for c in issue["changes"].values() if c["action"] == "set_missing")
    copy = apply_changes(df, [change])
    assert summarize_numeric(copy)["age"]["mean"] == 55.56
    assert df.loc[5, "age"] == 150                   # the original still has 150


# ---- 2. The duplicate example ----

def test_duplicate_is_found_and_excluded_in_the_copy(df):
    issue = issue_of_kind(explain_quality_issues(df), "duplicate rows")
    assert issue["row_numbers"] == [10]
    change = next(iter(issue["changes"].values()))   # "exclude the repeated rows"
    copy = apply_changes(df, [change])
    assert len(copy) == 9 and len(df) == 10
    assert summarize_numeric(copy)["age"]["mean"] == 66.67


# ---- 3. End to end: both fixes, the original, the log and the report ----

def both_changes(df):
    issues = explain_quality_issues(df, ranges=RULES["ranges"])
    exclude_150 = next(c for c in issue_of_kind(issues, "unexpected value")["changes"].values()
                       if c["action"] == "exclude_rows")
    exclude_dup = next(iter(issue_of_kind(issues, "duplicate rows")["changes"].values()))
    return [exclude_150, exclude_dup]


def test_original_fingerprint_never_changes(df):
    before = fingerprint(df)
    changes = both_changes(df)
    copy = apply_changes(df, changes)
    generate_report(copy, "validation.csv", changes=changes)
    for name in TOOLS:                               # every AI tool, on the original
        if name != "make_chart":                     # a chart needs a column; tested elsewhere
            run_tool(name, {}, df, ToolOutputs())
    assert fingerprint(df) == before
    assert fingerprint(copy) != before               # ... but the copy IS different


def test_excluded_rows_no_longer_affect_the_mean(df):
    copy = apply_changes(df, both_changes(df))
    assert len(copy) == 8
    assert summarize_numeric(copy)["age"]["mean"] == 56.25


def test_report_shows_the_copy_the_changes_and_the_log(df):
    pypdf = pytest.importorskip("pypdf")             # only to READ the PDF in this test
    changes = both_changes(df)
    log = [make_entry("Applied", c["issue"], "excluded", c["rows"], "checked source")
           for c in changes]
    pdf = generate_report(apply_changes(df, changes), "validation.csv",
                          changes=changes, decisions=log)
    text = " ".join(p.extract_text() for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)
    assert "analysis copy" in text and "Decision log" in text
    assert "8 rows" in text                          # 10 rows minus the 2 excluded
    assert "56.25" in text                           # the new mean age, not 65.0


# ---- 4. Safety: only a human can change the data ----

def test_ai_has_no_tool_that_changes_data():
    words = ("apply", "exclude", "delete", "remove", "set_missing", "replace", "change", "fix")
    for name, (description, *_rest) in TOOLS.items():
        assert not any(w in name.lower() for w in words), name


# ---- 5. The new limitations are in the report ----

def test_report_lists_the_new_limitations():
    text = " ".join(LIMITATIONS)
    # Part A feedback Step 3: cross-column rules are checked now, but only the user's rules
    assert "Cross-column rules" in text and "does not invent rules" in text
    # Part A feedback Step 2: dates ARE checked now, against fixed limits only
    assert "Dates are only checked against fixed limits" in text
    assert "Wrong units" in text
