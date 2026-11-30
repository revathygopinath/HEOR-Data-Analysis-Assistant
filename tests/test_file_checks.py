"""Tests for validation/file_checks.py. Run with:  pytest"""

import pytest

from validation.file_checks import FileCheckError, load_csv


def test_good_csv_loads():
    df = load_csv("demo.csv", b"age,sex\n50,Male\n60,Female\n")
    assert df.shape == (2, 2)          # 2 rows, 2 columns
    assert list(df.columns) == ["age", "sex"]


def test_wrong_extension_is_rejected():
    with pytest.raises(FileCheckError):
        load_csv("demo.xlsx", b"age\n50\n")


def test_empty_file_is_rejected():
    with pytest.raises(FileCheckError):
        load_csv("demo.csv", b"")


def test_headers_but_no_rows_is_rejected():
    with pytest.raises(FileCheckError):
        load_csv("demo.csv", b"age,sex\n")


def test_repeated_column_names_are_rejected():
    with pytest.raises(FileCheckError):
        load_csv("demo.csv", b"age,age\n50,60\n")


# ---------------------------------------------------------------------------
# V2 Step 1: Excel (.xlsx) upload with worksheet selection
# ---------------------------------------------------------------------------
import io

import pandas as pd

from validation.file_checks import list_excel_sheets, load_excel, load_table


def make_xlsx(sheets: dict) -> bytes:
    """Build a small Excel file in memory. sheets = {sheet name: DataFrame}."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
    return buffer.getvalue()


PATIENTS = pd.DataFrame({"age": [50, 60, 70], "sex": ["Male", "Female", "Male"]})
NOTES = pd.DataFrame({"note": ["made-up data"]})


def test_sheet_names_are_listed_in_order():
    xlsx = make_xlsx({"Notes": NOTES, "Patients": PATIENTS})
    assert list_excel_sheets("demo.xlsx", xlsx) == ["Notes", "Patients"]


def test_chosen_sheet_is_loaded():
    xlsx = make_xlsx({"Notes": NOTES, "Patients": PATIENTS})
    df = load_excel("demo.xlsx", xlsx, "Patients")
    assert df.shape == (3, 2)
    assert list(df.columns) == ["age", "sex"]
    assert df["age"].tolist() == [50, 60, 70]       # values unchanged


def test_excel_and_csv_give_the_same_table():
    xlsx = make_xlsx({"Patients": PATIENTS})
    from_excel = load_table("demo.xlsx", xlsx, "Patients")
    from_csv = load_table("demo.csv", PATIENTS.to_csv(index=False).encode())
    pd.testing.assert_frame_equal(from_excel, from_csv)


def test_missing_sheet_name_is_rejected():
    xlsx = make_xlsx({"Patients": PATIENTS})
    with pytest.raises(FileCheckError):
        load_excel("demo.xlsx", xlsx, "Wrong name")


def test_excel_needs_a_sheet_choice():
    xlsx = make_xlsx({"Patients": PATIENTS})
    with pytest.raises(FileCheckError):
        load_table("demo.xlsx", xlsx)          # no sheet given


def test_empty_sheet_is_rejected():
    xlsx = make_xlsx({"Patients": PATIENTS, "Blank": pd.DataFrame()})
    with pytest.raises(FileCheckError):
        load_excel("demo.xlsx", xlsx, "Blank")


def test_sheet_with_headers_but_no_rows_is_rejected():
    xlsx = make_xlsx({"Patients": PATIENTS.iloc[0:0]})
    with pytest.raises(FileCheckError):
        load_excel("demo.xlsx", xlsx, "Patients")


def test_broken_excel_file_is_rejected():
    with pytest.raises(FileCheckError):
        list_excel_sheets("demo.xlsx", b"this is not really an excel file")


def test_old_xls_format_gets_a_helpful_message():
    with pytest.raises(FileCheckError, match="old Excel format"):
        list_excel_sheets("demo.xls", b"anything")


def test_other_file_types_are_rejected():
    with pytest.raises(FileCheckError):
        load_table("demo.txt", b"age\n50\n")


def test_blank_column_header_is_rejected():
    with pytest.raises(FileCheckError, match="no name"):
        load_csv("demo.csv", b"age,,sex\n50,1,Male\n")
