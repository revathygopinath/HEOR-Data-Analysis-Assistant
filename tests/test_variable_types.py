"""Tests for tools/variable_types.py (guessing and checking column types)."""

import pandas as pd

from tools.variable_types import check_all_choices, check_type_choice, guess_type, guess_types


def kind(values, name="col"):
    """Shortcut: the guessed type only (not the reason)."""
    return guess_type(pd.Series(values, name=name))[0]


# ---- Guessing ----

def test_numbers_are_numerical():
    assert kind([50, 61, 72, 80]) == "numerical"


def test_two_values_are_binary_even_when_coded_as_numbers():
    assert kind([0, 1, 1, 0]) == "binary"
    assert kind(["Yes", "No", "Yes"]) == "binary"


def test_text_with_few_values_is_categorical():
    assert kind(["G1", "G2", "G3a", "G2"]) == "categorical"


def test_id_by_name():
    assert kind([1, 2, 3], name="patient_id") == "id"
    assert kind(["A", "B", "C"], name="Subject ID") == "id"


def test_covid_is_not_an_id():
    # V1's rule "name ends in id" would have called this an ID
    assert kind(["Yes", "No", "Yes"], name="covid") == "binary"


def test_mostly_unique_text_is_an_id():
    assert kind([f"X{i}" for i in range(20)], name="code") == "id"


def test_date_text_is_date():
    assert kind(["2021-03-01", "2022-04-05", "2020-01-31"]) == "date"


def test_real_dates_are_date():
    assert kind(pd.to_datetime(["2021-03-01", "2022-04-05", "2020-01-31"])) == "date"


def test_empty_column_asks_the_user():
    kind_, reason = guess_type(pd.Series([None, None], name="x"))
    assert kind_ == "categorical"
    assert "choose" in reason.lower()


def test_guess_types_covers_every_column_and_does_not_change_data():
    df = pd.DataFrame({"patient_id": ["P1", "P2"], "age": [50, 60], "sex": ["M", "F"]})
    before = df.copy()
    result = guess_types(df)
    assert set(result) == {"patient_id", "age", "sex"}
    assert all("reason" in r for r in result.values())
    pd.testing.assert_frame_equal(df, before)     # data unchanged


# ---- Checking the user's choice ----

def test_text_cannot_be_numerical():
    level, message = check_type_choice(pd.Series(["50", "sixty"]), "numerical")
    assert level == "error"
    assert "sixty" in message


def test_three_values_cannot_be_binary():
    level, _ = check_type_choice(pd.Series(["Male", "Female", "Unknown"]), "binary")
    assert level == "error"


def test_numbers_can_be_categorical():
    # e.g. CKD stage coded 1-5: the user may choose categorical. This is fine.
    assert check_type_choice(pd.Series([1, 2, 3, 4, 5]), "categorical") is None


def test_bad_dates_give_a_warning_not_an_error():
    level, _ = check_type_choice(pd.Series(["2021-03-01", "not a date"]), "date")
    assert level == "warning"


def test_check_all_choices_returns_only_problems():
    df = pd.DataFrame({"age": [50, 60, 70], "sex": ["M", "F", "U"]})
    problems = check_all_choices(df, {"age": "numerical", "sex": "binary"})
    assert list(problems) == ["sex"]



def test_ckd_demo_data_guesses():
    from pathlib import Path
    data = Path(__file__).resolve().parent.parent / "data" / "synthetic_ckd_patients.csv"
    types = {c: r["type"] for c, r in guess_types(pd.read_csv(data)).items()}
    assert types == {
        "patient_id": "id", "age": "numerical",
        "sex": "categorical",          # Male, Female AND the planted "Unknown" = 3 values
        "eGFR": "numerical", "diabetes": "binary",
        "systolic_bp": "numerical", "ckd_stage": "categorical",
    }


def test_two_measurements_are_not_binary():
    # In a tiny table, age might have only 2 values. That is still a measurement.
    assert kind([50, 60, 50]) == "numerical"
