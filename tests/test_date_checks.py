"""Tests for tools/date_checks.py (Part A feedback, Step 2).

Every expected result was worked out by hand. "Today" is fixed to
8 December 2026 so the tests give the same answer on any day.
"""

from datetime import date
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from tools.analysis_copy import apply_changes
from tools.data_quality import assess_data_quality
from tools.date_checks import check_dates, read_dates
from tools.quality_issues import explain_quality_issues
from tools.variable_types import guess_type

TODAY = date(2026, 12, 8)

# 8 patients. Planted:
#   row 3: 2021-02-30  (no 30 February -> cannot be read)
#   row 4: unknown     (a word -> cannot be read)
#   row 5: 2031-05-10  (future)
#   row 6: 1021-06-01  (before 1900)
#   row 8: 15/03/2020  (day/month/year, the others are year-month-day -> mixed)
DF = pd.DataFrame({
    "patient_id": [f"P{i}" for i in range(1, 9)],
    "visit_date": ["2020-01-10", "2021-06-15", "2021-02-30", "unknown",
                   "2031-05-10", "1021-06-01", "2022-11-30", "15/03/2020"],
    "age": [50, 60, 70, 55, 65, 75, 45, 80],
})
TYPES = {"patient_id": "id", "visit_date": "date", "age": "numerical"}


def visit():
    return check_dates(DF, TYPES, today=TODAY)["visit_date"]


# ---- 1. Reading dates ----

def test_both_formats_are_read_day_first_by_default():
    dates, _ = read_dates(pd.Series(["2021-03-05", "05/03/2021"]))
    assert dates.tolist() == [pd.Timestamp("2021-03-05"), pd.Timestamp("2021-03-05")]


def test_us_style_when_asked():
    dates, _ = read_dates(pd.Series(["05/03/2021"]), day_first=False)
    assert dates.tolist() == [pd.Timestamp("2021-05-03")]          # 3 May


def test_excel_dates_are_used_as_they_are():
    already = pd.Series(pd.to_datetime(["2020-01-01", "2035-01-01"]))
    df = pd.DataFrame({"d": already})
    info = check_dates(df, {"d": "date"}, today=TODAY)["d"]
    assert info["future"]["rows"] == [2]
    assert info["unreadable"]["rows"] == []


# ---- 2. The four checks ----

def test_unreadable_dates():
    assert visit()["unreadable"] == {"rows": [3, 4], "values": ["2021-02-30", "unknown"]}


def test_future_dates():
    assert visit()["future"] == {"rows": [5], "values": ["2031-05-10"]}


def test_too_old_dates():
    assert visit()["too_old"] == {"rows": [6], "values": ["1021-06-01"]}


def test_mixed_formats():
    info = visit()
    # readable dates: rows 1, 2, 5, 6, 7 are year-month-day (5); row 8 is day/month/year (1)
    assert info["formats"] == {"year-month-day (e.g. 2021-03-05)": 5,
                               "day/month/year (e.g. 05/03/2021)": 1}
    assert info["mixed_formats"] is True
    assert info["minority_rows"] == [8]


def test_earliest_and_latest_leave_out_impossible_dates():
    info = visit()
    # believable: 2020-01-10, 2021-06-15, 2022-11-30, 2020-03-15 (row 8)
    assert info["earliest"] == "2020-01-10"
    assert info["latest"] == "2022-11-30"
    assert info["n_dates"] == 6          # 8 rows - 2 unreadable


def test_clean_dates_give_no_problems():
    df = pd.DataFrame({"d": ["2020-01-01", "2021-05-06", "2022-12-31"]})
    info = check_dates(df, {"d": "date"}, today=TODAY)["d"]
    assert (info["unreadable"]["rows"], info["future"]["rows"], info["too_old"]["rows"]) == ([], [], [])
    assert info["mixed_formats"] is False


def test_only_date_columns_are_checked():
    assert list(check_dates(DF, TYPES, today=TODAY)) == ["visit_date"]


# ---- 3. A few bad values do not hide a date column ----

def test_column_with_a_few_bad_values_is_still_guessed_as_date():
    values = pd.Series([f"2020-01-{d:02d}" for d in range(1, 20)] + ["unknown"])
    assert guess_type(values)[0] == "date"                 # 19 of 20 = 95% date-like


# ---- 4. Part of the data-quality check; never changes the data ----

def test_quality_check_includes_dates_and_keeps_data():
    before = DF.copy(deep=True)
    quality = assess_data_quality(DF, TYPES)
    assert "visit_date" in quality["date_checks"]
    assert any("cannot be read as a date" in line for line in quality["summary"])
    pd.testing.assert_frame_equal(DF, before)


# ---- 5. Issue cards ----

def date_cards():
    return {i["title"]: i for i in explain_quality_issues(DF, TYPES) if "date" in i["kind"]}


def test_one_card_per_problem():
    titles = set(date_cards())
    assert "visit_date: 2 dates cannot be read as a date (rows 3, 4)" in titles
    assert "visit_date: 1 date before 1900-01-01 (row 6)" in titles
    assert any(t.startswith("visit_date: dates written in 2 different formats") for t in titles)


def test_set_missing_action_works_on_the_copy():
    card = date_cards()["visit_date: 2 dates cannot be read as a date (rows 3, 4)"]
    change = next(c for c in card["changes"].values() if c["action"] == "set_missing")
    copy = apply_changes(DF, [change])
    assert copy["visit_date"].isna().sum() == 2
    assert DF["visit_date"].isna().sum() == 0             # the original is unchanged


def test_mixed_format_card_has_no_automatic_fix():
    card = next(c for t, c in date_cards().items() if "different formats" in t)
    assert card["changes"] == {}                          # a human must check the source


# ---- 6. The page ----

def test_page_shows_the_dates_section():
    demo = Path(__file__).resolve().parent.parent / "data" / "synthetic_t2d_date_demo.csv"
    at = AppTest.from_file("../pages/3_Data_Quality.py")
    at.session_state["dataset"] = pd.read_csv(demo)
    at.session_state["dataset_name"] = "synthetic_t2d_date_demo.csv"
    at.run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    # rows 6 and 13 cannot be read, row 21 future, row 34 before 1900 = 4
    assert metrics["Date problems"] == "4"
    assert "6. Dates" in [h.value for h in at.subheader]
