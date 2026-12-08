"""Tests for tools/standardisation.py (Part A feedback, Step 1).

The question: does the app find values that are the SAME answer written in
different ways (M / Male / male / "Male "), suggest a sensible standard,
and never change the data by itself?
Every expected number below was counted by hand.
"""

import pandas as pd

from tools.analysis_copy import apply_changes
from tools.data_quality import assess_data_quality
from tools.quality_issues import explain_quality_issues
from tools.standardisation import find_value_variants

# 8 patients. Planted spellings:
#   sex:      Male x3, M (row 4), male (row 5), "Male " with a space (row 6), Female x2
#   diabetes: Yes x2, yes (row 3), No x5
#   severity: Mild, Moderate, M (row 8) -> "M" is NOT grouped: two words start with M
DF = pd.DataFrame({
    "patient_id": ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"],
    "sex": ["Male", "Male", "Male", "M", "male", "Male ", "Female", "Female"],
    "diabetes": ["Yes", "Yes", "yes", "No", "No", "No", "No", "No"],
    "severity": ["Mild", "Moderate", "Mild", "Mild", "Moderate", "Mild", "Mild", "M"],
    "age": [50, 60, 70, 55, 65, 75, 45, 80],
})
TYPES = {"patient_id": "id", "sex": "categorical", "diabetes": "binary",
         "severity": "categorical", "age": "numerical"}


def groups_by_column(df=DF, allowed=None):
    return {g["column"]: g for g in find_value_variants(df, TYPES, allowed)}


# ---- 1. Finding the groups ----

def test_sex_variants_are_found_and_counted():
    sex = groups_by_column()["sex"]
    assert sex["standard"] == "Male"
    assert sex["variants"] == {"Male": 3, "M": 1, "male": 1, "Male ": 1}
    assert sex["rows_to_change"] == [4, 5, 6]          # M, male, "Male "


def test_upper_lower_case_is_found():
    diabetes = groups_by_column()["diabetes"]
    assert diabetes["standard"] == "Yes"
    assert diabetes["rows_to_change"] == [3]


def test_one_letter_is_not_guessed_when_two_words_fit():
    # "M" could be Mild or Moderate -> we do not guess, so no group for severity
    assert "severity" not in groups_by_column()


def test_clean_column_gives_nothing():
    clean = DF.assign(sex=["Male"] * 6 + ["Female"] * 2,
                      diabetes=["Yes"] * 3 + ["No"] * 5)
    assert set(groups_by_column(clean)) == set()


def test_numbers_and_ids_are_not_checked():
    # a 0/1 column cannot be "spelt" differently, and IDs are not categories
    df = DF.assign(diabetes=[1, 1, 1, 0, 0, 0, 0, 0])
    assert "diabetes" not in groups_by_column(df)
    assert "patient_id" not in groups_by_column(df)


# ---- 2. Which spelling is suggested ----

def test_dictionary_spelling_wins():
    # The study dictionary says the codes are M / F, so "M" is the standard
    sex = groups_by_column(allowed={"sex": ["M", "F"]})["sex"]
    assert sex["standard"] == "M"
    assert sex["rows_to_change"] == [1, 2, 3, 5, 6]


def test_dictionary_spelling_used_even_if_not_in_the_data():
    df = DF.assign(sex=["male", "M", "male", "M", "male", "male", "Female", "Female"])
    sex = groups_by_column(df, allowed={"sex": ["Male", "Female"]})["sex"]
    assert sex["standard"] == "Male"
    assert sex["rows_to_change"] == [1, 2, 3, 4, 5, 6]


# ---- 3. It is part of the data-quality check, and never changes the data ----

def test_quality_check_reports_variants_and_keeps_data():
    before = DF.copy(deep=True)
    quality = assess_data_quality(DF, TYPES)
    assert [g["column"] for g in quality["value_variants"]] == ["sex", "diabetes"]
    assert any("may be the same value" in line for line in quality["summary"])
    pd.testing.assert_frame_equal(DF, before)          # nothing was changed


# ---- 4. The issue card: impact numbers and the 'Replace' action ----

def variant_issue(column, allowed=None):
    issues = explain_quality_issues(DF, TYPES, allowed=allowed)
    return next(i for i in issues if i["kind"] == "spelling variants" and i["column"] == column)


def test_issue_card_shows_counts_now_and_after():
    issue = variant_issue("sex")
    rows = {r["statistic"]: r for r in issue["impact"]}
    # now: Male = 3 of 8 = 37.5%; after: Male = 6 of 8 = 75.0%
    assert rows["Male n (%)"]["with"] == "3 (37.5%)"
    assert rows["Male n (%)"]["without"] == "6 (75.0%)"
    # 'M' was 1 of 8 = 12.5% now, and disappears after
    assert rows["M n (%)"] == {"statistic": "M n (%)", "with": "1 (12.5%)",
                               "without": "0 (0.0%)"}
    assert issue["impact_labels"] == ("now", "after standardising")


def test_replace_action_builds_a_change_that_works():
    issue = variant_issue("sex")
    change = issue["changes"][issue["actions"][0]]
    assert change["action"] == "replace_value"
    assert change["rows"] == [4, 5, 6]
    assert change["new_value"] == "Male"
    copy = apply_changes(DF, [change])
    assert copy["sex"].value_counts().to_dict() == {"Male": 6, "Female": 2}
    assert DF.loc[3, "sex"] == "M"                     # the original is still the same


def test_no_double_card_when_dictionary_also_flags_it():
    # With a dictionary, "M" is ALSO an unexpected value. We show it once only.
    issues = explain_quality_issues(DF, TYPES, allowed={"sex": ["Male", "Female"]})
    titles = [i["title"] for i in issues if i["column"] == "sex"]
    assert len(titles) == 1
    assert "may mean 'Male'" in titles[0]
