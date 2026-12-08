"""Tests for pages/3_Data_Dictionary.py."""

import pandas as pd
from streamlit.testing.v1 import AppTest

PAGE = "../pages/3_Data_Dictionary.py"
DF = pd.DataFrame({"age": [45, 60, 150], "sex": ["Male", "Female", "Male"]})


def load():
    at = AppTest.from_file(PAGE)
    at.session_state["dataset"] = DF
    at.session_state["dataset_name"] = "demo.csv"
    return at


def test_page_without_data_shows_warning():
    at = AppTest.from_file(PAGE).run()
    assert "upload" in at.warning[0].value.lower()


def test_no_dictionary_is_fine():
    at = load().run()
    assert not at.exception
    assert "optional" in at.caption[-1].value


def test_saving_the_template_saves_a_dictionary():
    at = load().run()
    at.button[0].click().run()                       # "Save data dictionary"
    name, dictionary = at.session_state["data_dictionary"]
    assert name == "demo.csv"
    assert dictionary["sex"]["allowed"] == ["Female", "Male"]


def test_saved_dictionary_is_shown_and_can_be_removed():
    at = load()
    at.session_state["data_dictionary"] = ("demo.csv", {
        "age": {"label": "Age", "unit": "years", "allowed": None, "min": 0.0, "max": 120.0}})
    at.run()
    # Part A feedback Step 3: the rules section is now below, so look at every caption
    assert any("a data dictionary is saved" in c.value for c in at.caption)
    at.button[1].click().run()                       # "Remove data dictionary"
    assert "data_dictionary" not in at.session_state


def test_quality_page_uses_the_saved_dictionary():
    at = AppTest.from_file("../pages/3_Data_Quality.py")
    at.session_state["dataset"] = DF
    at.session_state["dataset_name"] = "demo.csv"
    at.session_state["data_dictionary"] = ("demo.csv", {
        "age": {"label": "Age", "unit": "years", "allowed": None, "min": 0.0, "max": 120.0}})
    at.run()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Unexpected values"] == "1"       # age 150, from the user's rule
