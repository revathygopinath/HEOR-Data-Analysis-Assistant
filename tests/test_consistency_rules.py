"""Tests for cross-column rules (Part A feedback, Step 3):
validation/consistency_rules.py (reading and checking the rules) and
tools/consistency.py (applying them to the data).

Every expected row number below was found by hand.
"""

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from tools.analysis_copy import apply_changes
from tools.consistency import check_consistency
from tools.data_quality import assess_data_quality
from tools.quality_issues import explain_quality_issues
from validation.consistency_rules import (check_rules, describe_rule, example_rules,
                                          read_rules_file)

# 6 hospital stays. Planted:
#   row 2: discharged 3 days BEFORE admission
#   row 4: age_at_diagnosis 70 > age 65
#   row 5: Male + pregnant Yes
#   row 6: discharge_date empty -> "not checked" for the date rule
DF = pd.DataFrame({
    "patient_id": ["P1", "P2", "P3", "P4", "P5", "P6"],
    "admission_date": ["2021-01-10", "2021-02-10", "2021-03-01", "2021-04-01",
                       "2021-05-01", "2021-06-01"],
    "discharge_date": ["2021-01-15", "2021-02-07", "2021-03-01", "2021-04-09",
                       "2021-05-03", None],
    "age": [60, 55, 70, 65, 50, 45],
    "age_at_diagnosis": [55, 50, 70, 70, 41, 40],
    "sex": ["Female", "Male", "Female", "Male", "Male", "Female"],
    "pregnant": ["No", "No", "Yes", "No", "Yes", "No"],
})
TYPES = {"patient_id": "id", "admission_date": "date", "discharge_date": "date",
         "age": "numerical", "age_at_diagnosis": "numerical", "sex": "binary",
         "pregnant": "binary"}
RULES_TABLE = pd.DataFrame([
    {"rule": "Discharge after admission", "column": "discharge_date", "check": ">=",
     "compare_to": "admission_date", "if_column": None, "if_value": None},
    {"rule": "Diagnosis age", "column": "age_at_diagnosis", "check": "<=",
     "compare_to": "age", "if_column": None, "if_value": None},
    {"rule": "Men not pregnant", "column": "pregnant", "check": "!=",
     "compare_to": "Yes", "if_column": "sex", "if_value": "Male"},
])


def good_rules():
    rules, problems = check_rules(RULES_TABLE, DF, TYPES)
    assert problems == []
    return rules


def results():
    return {r["rule"]: r for r in check_consistency(DF, good_rules(), TYPES)}


# ---- 1. Applying the rules ----

def test_discharge_before_admission_is_found():
    r = results()["Discharge after admission"]
    assert r["rows"] == [2]
    assert r["n_rows_checked"] == 5          # row 6 has no discharge date
    assert r["n_not_checked"] == 1
    # same-day discharge (row 3) is fine: >= allows equal dates
    assert r["examples"] == [{"row": 2, "discharge_date": "2021-02-07",
                              "admission_date": "2021-02-10"}]


def test_number_rule():
    assert results()["Diagnosis age"]["rows"] == [4]          # 70 > 65


def test_rule_with_a_condition_only_checks_those_rows():
    r = results()["Men not pregnant"]
    # Only the 3 Male rows (2, 4, 5) are checked. Row 3 is Female + Yes: fine.
    assert r["n_rows_checked"] == 3
    assert r["rows"] == [5]


def test_no_rules_means_nothing_checked():
    assert check_consistency(DF, None) == []
    quality = assess_data_quality(DF, TYPES)
    assert quality["rules_checked"] is False


def test_rule_with_a_fixed_date():
    table = pd.DataFrame([{"rule": "Study period", "column": "admission_date", "check": ">=",
                           "compare_to": "2021-03-01"}])
    rules, problems = check_rules(table, DF, TYPES)
    assert problems == []
    assert check_consistency(DF, rules, TYPES)[0]["rows"] == [1, 2]


# ---- 2. Checking the rules table (bad rules are not used) ----

def problems_for(**row):
    full = {"rule": "test", "column": "age", "check": "<=", "compare_to": "100",
            "if_column": None, "if_value": None, **row}
    return check_rules(pd.DataFrame([full]), DF, TYPES)[1]


def test_unknown_column_is_an_error():
    assert "no column 'weight'" in problems_for(column="weight")[0][1]


def test_unknown_check_is_an_error():
    assert "not known" in problems_for(check="=>")[0][1]


def test_order_check_on_text_is_an_error():
    assert "holds text" in problems_for(column="sex", check=">", compare_to="Male")[0][1]


def test_date_compared_with_number_is_an_error():
    problem = problems_for(column="discharge_date", check=">=", compare_to="age")[0]
    assert problem[0] == "error" and "same kind" in problem[1]


def test_if_column_needs_if_value():
    assert "both if_column and if_value" in problems_for(if_column="sex")[0][1]


def test_value_not_in_data_is_a_warning():
    level, message = problems_for(column="pregnant", check="!=", compare_to="Ja")[0]
    assert level == "warning" and "does not appear" in message


def test_example_file_can_be_read():
    data = example_rules().to_csv(index=False).encode("utf-8")
    table = read_rules_file("rules.csv", data)
    assert list(table["check"]) == [">=", "<=", "!="]


def test_plain_english_description():
    rules = good_rules()
    assert describe_rule(rules[0]) == "discharge_date must be on or after admission_date"
    assert describe_rule(rules[2]) == "pregnant must not be Yes (only where sex = Male)"


# ---- 3. Issue cards; the data is never changed ----

def test_issue_card_and_its_action():
    before = DF.copy(deep=True)
    cards = [i for i in explain_quality_issues(DF, TYPES, rules=good_rules())
             if i["kind"] == "rule broken"]
    assert [c["title"] for c in cards] == [
        "Rule 'Discharge after admission': 1 row breaks it",
        "Rule 'Diagnosis age': 1 row breaks it",
        "Rule 'Men not pregnant': 1 row breaks it"]
    exclude = next(c for c in cards[0]["changes"].values() if c["action"] == "exclude_rows")
    assert exclude["rows"] == [2]
    assert len(apply_changes(DF, [exclude])) == 5
    pd.testing.assert_frame_equal(DF, before)              # the original is unchanged


# ---- 4. The demo files and the page ----

DATA = Path(__file__).resolve().parent.parent / "data"


def test_demo_file_has_the_planted_problems():
    df = pd.read_csv(DATA / "synthetic_admissions.csv")
    table = read_rules_file("r.csv", (DATA / "synthetic_admissions_rules.csv").read_bytes())
    rules, problems = check_rules(table, df)
    assert problems == []
    found = {r["rule"]: r["rows"] for r in check_consistency(df, rules)}
    assert found == {"Discharge on or after admission": [8, 27, 61],
                     "Diagnosis age not above current age": [15, 44],
                     "Male patients cannot be pregnant": [32]}


def test_quality_page_shows_the_rules():
    df = pd.read_csv(DATA / "synthetic_admissions.csv")
    table = read_rules_file("r.csv", (DATA / "synthetic_admissions_rules.csv").read_bytes())
    rules, _ = check_rules(table, df)
    at = AppTest.from_file("../pages/3_Data_Quality.py")
    at.session_state["dataset"] = df
    at.session_state["dataset_name"] = "synthetic_admissions.csv"
    at.session_state["consistency_rules"] = ("synthetic_admissions.csv", rules)
    at.run()
    assert not at.exception
    assert "7. Cross-column rules" in [h.value for h in at.subheader]
    assert len(at.dataframe) >= 1
