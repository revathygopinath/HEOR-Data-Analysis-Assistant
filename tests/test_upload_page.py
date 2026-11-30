"""Tests for pages/1_Upload.py.

Streamlit's test tool cannot click the upload box, so we put a file into
session memory directly. This is the same as "uploaded earlier, then came
back from another page".
"""

import io

import pandas as pd
from streamlit.testing.v1 import AppTest

PAGE = "../pages/1_Upload.py"


def make_xlsx() -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({"note": ["made-up"]}).to_excel(writer, sheet_name="About", index=False)
        pd.DataFrame({"age": [50, 60], "sex": ["Male", "Female"]}).to_excel(
            writer, sheet_name="Patients", index=False)
    return buffer.getvalue()


def test_empty_page_has_no_dropdown():
    at = AppTest.from_file(PAGE).run()
    assert not at.exception
    assert len(at.selectbox) == 0


def test_coming_back_keeps_file_and_lets_you_switch_sheet():
    at = AppTest.from_file(PAGE)
    at.session_state["uploaded_file"] = ("demo.xlsx", make_xlsx())
    at.session_state["chosen_sheet"] = "About"
    at.run()

    # The dropdown is back, still on the sheet chosen before
    assert at.selectbox[0].value == "About"
    assert at.session_state["dataset_name"] == "demo.xlsx (sheet: About)"

    # Switch to Patients WITHOUT uploading again
    at.selectbox[0].select("Patients").run()
    assert at.session_state["dataset_name"] == "demo.xlsx (sheet: Patients)"
    assert at.session_state["dataset"].shape == (2, 2)


def test_remembered_csv_is_loaded_again():
    at = AppTest.from_file(PAGE)
    at.session_state["uploaded_file"] = ("demo.csv", b"age,sex\n50,Male\n")
    at.run()
    assert len(at.selectbox) == 0
    assert at.session_state["dataset_name"] == "demo.csv"
