"""Tests for pages/2_Variable_Setup.py."""

import pandas as pd
from streamlit.testing.v1 import AppTest

PAGE = "../pages/2_Variable_Setup.py"


def load(df, name="demo.csv"):
    at = AppTest.from_file(PAGE)
    at.session_state["dataset"] = df
    at.session_state["dataset_name"] = name
    return at


def test_page_without_data_shows_warning():
    at = AppTest.from_file(PAGE).run()
    assert "upload" in at.warning[0].value.lower()


def test_confirm_saves_the_types():
    df = pd.DataFrame({"patient_id": ["P1", "P2", "P3"], "age": [50, 60, 70],
                       "sex": ["Male", "Female", "Male"]})
    at = load(df).run()
    assert not at.exception
    at.button[0].click().run()
    name, types = at.session_state["variable_types"]
    assert name == "demo.csv"
    assert types == {"patient_id": "id", "age": "numerical", "sex": "binary"}


def test_confirmed_types_are_forgotten_for_a_new_dataset():
    df = pd.DataFrame({"age": [50, 60, 70]})
    at = load(df)
    at.session_state["variable_types"] = ("old_file.csv", {"x": "numerical"})
    at.run()
    assert "not confirmed" in at.caption[-1].value.lower()


def test_confirming_types_starts_a_fresh_ai_chat():
    df = pd.DataFrame({"age": [50, 60, 70]})
    at = load(df)
    at.session_state["chat_messages"] = [{"role": "user", "text": "old question"}]
    at.run()
    at.button[0].click().run()
    assert "chat_messages" not in at.session_state
