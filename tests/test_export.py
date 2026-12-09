"""Tests for Part B Step 3: Excel and editable Word exports.

The most important check: the numbers in the files are EXACTLY the numbers
the app shows (they come from the same Table 1 and missing-data dicts).
We open the files again with openpyxl and python-docx and read them back.
"""

import io

import docx
import openpyxl
import pandas as pd
import pytest

from tools.baseline_table import baseline_as_dataframe, make_baseline_table
from tools.export import (EXPLORATORY, Section, build_results_excel, build_word_report,
                          table_sections)
from tools.report import LIMITATIONS, METHODS

TYPES = {"patient_id": "id", "visit_date": "date", "age": "numerical",
         "sex": "categorical", "diabetes": "binary", "egfr": "numerical"}


@pytest.fixture
def df():
    # 6 rows, 4 patients (the same small table as tests/test_baseline_table.py)
    return pd.DataFrame({
        "patient_id": ["P1", "P1", "P2", "P3", "P4", "P4"],
        "visit_date": ["2021-03-01", "2021-01-01", "2021-02-01", "2021-02-01",
                       "2021-05-01", "2021-06-01"],
        "age": [50, 52, 60, 70, 80, 81],
        "sex": ["Male", "Male", "Female", "Female", "Male", "Male"],
        "diabetes": ["Yes", "Yes", "No", "No", "No", "No"],
        "egfr": [40, 30, 50, None, 60, 61],
    })


def read_excel(data: bytes):
    return openpyxl.load_workbook(io.BytesIO(data))


def read_word(data: bytes):
    return docx.Document(io.BytesIO(data))


# ---- 1. The sections ----

def test_two_sections_with_the_same_split(df):
    sections = table_sections(df, TYPES, group_by="diabetes")
    assert [s.sheet for s in sections] == ["Table 1", "Missing data"]
    for s in sections:
        assert list(s.table.columns)[1:] == ["Overall (N=4)", "diabetes: No (N=3)",
                                             "diabetes: Yes (N=1)"]
    assert any("no imputation" in note for note in sections[1].notes)


# ---- 2. Excel ----

def test_excel_has_one_sheet_per_table_plus_about(df):
    book = read_excel(build_results_excel(table_sections(df, TYPES), "demo.csv"))
    assert book.sheetnames == ["About", "Table 1", "Missing data"]
    about = [[c.value for c in row] for row in book["About"].iter_rows()]
    assert ["File", "demo.csv"] in about and ["Status", EXPLORATORY] in about


def test_excel_numbers_match_the_app_exactly(df):
    app_table = baseline_as_dataframe(make_baseline_table(df, TYPES, group_by="sex"))
    sheet = read_excel(build_results_excel(table_sections(df, TYPES, group_by="sex")))["Table 1"]
    assert sheet["A1"].value == "Table 1. Baseline characteristics"
    rows = [[c.value or "" for c in row] for row in sheet.iter_rows(min_row=3)]
    assert rows[0] == list(app_table.columns)                      # the header row
    assert rows[1:1 + len(app_table)] == app_table.astype(str).values.tolist()
    assert ["    Mean (SD)", "65.5 (12.2)", "65.0 (7.1)", "66.0 (19.8)"] in rows


def test_excel_keeps_the_notes_under_the_table(df):
    sheet = read_excel(build_results_excel(table_sections(df, TYPES)))["Table 1"]
    values = [c.value for c in sheet["A"] if c.value]
    assert any("6 rows for 4 patients" in str(v) for v in values)


def test_excel_header_is_bold(df):
    sheet = read_excel(build_results_excel(table_sections(df, TYPES)))["Table 1"]
    assert sheet["A3"].font.bold and sheet["A4"].font.bold     # header, then "age" heading
    assert not sheet["A5"].font.bold                           # "Mean (SD)" row


def test_long_sheet_names_are_cut_to_31_characters():
    section = Section("A title", "A very long sheet name that Excel would refuse",
                      pd.DataFrame({"a": [1]}))
    assert read_excel(build_results_excel([section])).sheetnames[1] == \
        "A very long sheet name that Exc"


# ---- 3. Word ----

def test_word_tables_are_real_and_editable_tables(df):
    doc = read_word(build_word_report(table_sections(df, TYPES, group_by="sex"), "demo.csv"))
    assert len(doc.tables) == 2                                 # Table 1 + missing data
    header = [c.text for c in doc.tables[0].rows[0].cells]
    assert header == ["Characteristic", "Overall (N=4)", "sex: Female (N=2)",
                      "sex: Male (N=2)"]
    rows = [[c.text for c in row.cells] for row in doc.tables[0].rows]
    assert ["Mean (SD)", "65.5 (12.2)", "65.0 (7.1)", "66.0 (19.8)"] in rows   # indent, no spaces


def test_word_has_title_label_and_handling_statement(df):
    doc = read_word(build_word_report(table_sections(df, TYPES), "demo.csv",
                                      methods=METHODS, limitations=LIMITATIONS))
    text = "\n".join(p.text for p in doc.paragraphs)
    assert "Preliminary HEOR Data Analysis Report" in text and EXPLORATORY in text
    assert "Dataset: demo.csv" in text
    assert "How missing data were handled: Missing values were not filled in" in text
    assert "Methods" in text and "Assumptions and limitations" in text
    assert "No AI explanation added." in text


def test_word_adds_explanation_and_quality_summary(df):
    doc = read_word(build_word_report(table_sections(df, TYPES), explanation="Short text.",
                                      quality_summary=["1 row is an exact copy."]))
    text = "\n".join(p.text for p in doc.paragraphs)
    assert "Short text." in text and "1 row is an exact copy." in text
    assert "No AI explanation added." not in text


def test_exports_do_not_change_the_data(df):
    before = df.copy()
    sections = table_sections(df, TYPES, group_by="diabetes")
    build_results_excel(sections)
    build_word_report(sections)
    pd.testing.assert_frame_equal(df, before)
