"""Tests for tools/longitudinal.py (Part A feedback, Step 4):
repeat visits vs true duplicates vs same-day conflicts.

Every expected number below was counted by hand.
"""

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from tools.analysis_copy import apply_changes
from tools.longitudinal import check_repeated_records
from tools.quality_issues import explain_quality_issues

# 7 rows, 3 patients:
#   P1: rows 1, 2, 3 on three different dates          -> 2 repeat visits (normal)
#   P2: rows 4 and 5, same date, all values the same   -> row 5 is a true duplicate
#   P3: rows 6 and 7, same date, egfr 40 vs 46         -> a conflict
DF = pd.DataFrame({
    "patient_id": ["P1", "P1", "P1", "P2", "P2", "P3", "P3"],
    "visit_date": ["2021-01-01", "2021-04-01", "2021-07-01", "2021-02-01", "2021-02-01",
                   "2021-03-01", "2021-03-01"],
    "egfr": [50.0, 48.0, 45.0, 60.0, 60.0, 40.0, 46.0],
    "sex": ["Male", "Male", "Male", "Female", "Female", "Male", "Male"],
})
TYPES = {"patient_id": "id", "visit_date": "date", "egfr": "numerical", "sex": "binary"}


def rep(df=DF, types=TYPES):
    return check_repeated_records(df, types)


# ---- 1. Counting patients and rows ----

def test_patients_and_rows():
    r = rep()
    assert (r["n_rows"], r["n_patients"], r["n_patients_with_repeats"]) == (7, 3, 3)
    assert r["rows_per_patient"] == {"min": 2, "median": 2.0, "max": 3}
    assert r["is_longitudinal"] is True


def test_the_three_cases():
    r = rep()
    # 7 rows - 3 patients = 4 extra rows; 1 duplicate + 1 conflict are same-day -> 2 visits
    assert r["repeat_visit_rows"] == 2
    assert r["true_duplicates"]["rows"] == [5]
    assert r["conflicts"]["rows"] == [6, 7]
    assert r["conflicts"]["groups"][0]["columns_that_differ"] == ["egfr"]


def test_same_day_in_two_formats_is_still_the_same_day():
    # Step 2's date reading: 2021-02-01 and 01/02/2021 are the same day (day/month/year)
    df = DF.copy()
    df.loc[4, "visit_date"] = "01/02/2021"
    r = rep(df)
    # The date TEXT differs, so this is not an exact copy... but it IS the same visit
    assert r["true_duplicates"]["rows"] == [5]


# ---- 2. When we cannot tell ----

def test_one_row_per_patient():
    df = DF.drop_duplicates("patient_id")
    r = rep(df)
    assert r["is_longitudinal"] is False
    assert r["note"] == "One row per patient. No repeated patients."


def test_no_id_column():
    r = rep(types={**TYPES, "patient_id": "categorical"})
    assert r["patient_column"] is None
    assert "cannot be told apart" in r["note"]


def test_no_date_column():
    r = rep(types={**TYPES, "visit_date": "categorical"})
    assert r["visit_column"] is None
    assert "cannot tell repeat visits from duplicates" in r["note"]
    assert r["conflicts"]["rows"] == []


# ---- 3. The issue card and its two actions ----

def conflict_card():
    return next(i for i in explain_quality_issues(DF, TYPES) if i["kind"] == "same-day conflict")


def test_conflict_card():
    card = conflict_card()
    assert card["title"] == "1 visit recorded twice with different values (rows 6, 7)"
    assert "P3 on 2021-03-01" in card["why"]


def test_keep_first_row_action():
    card = conflict_card()
    changes = list(card["changes"].values())
    assert [c["rows"] for c in changes] == [[7], [6, 7]]      # keep first / exclude both
    copy = apply_changes(DF, [changes[0]])
    assert len(copy) == 6 and DF.shape == (7, 4)              # original unchanged


def test_repeat_visits_get_no_card():
    kinds = [i["kind"] for i in explain_quality_issues(DF, TYPES)]
    assert kinds.count("same-day conflict") == 1          # only the conflict, not P1's visits


# ---- 4. Demo file and page ----

def test_demo_file():
    df = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "synthetic_admissions.csv")
    r = check_repeated_records(df)
    assert (r["n_rows"], r["n_patients"]) == (91, 60)
    assert r["true_duplicates"]["rows"] == [90]               # copy of row 3
    assert r["conflicts"]["rows"] == [5, 91]                  # row 5 with another egfr
    assert r["repeat_visit_rows"] == 29                       # 91 - 60 - 2


def test_page_shows_patients_and_visits():
    at = AppTest.from_file("../pages/3_Data_Quality.py")
    at.session_state["dataset"] = DF
    at.session_state["dataset_name"] = "visits.csv"
    at.session_state["variable_types"] = ("visits.csv", TYPES)
    at.run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Patients"] == "3"
    assert metrics["Repeat visits (normal)"] == "2"
    assert metrics["Same-day conflicts"] == "1"
    assert any("count each patient once" in w.value for w in at.warning)
