"""Checks the demo Excel file in data/ loads and matches the demo CSV.

This also proves the V1 tools work on Excel data without any change.
"""

from pathlib import Path

import pandas as pd

from tools.data_quality import assess_data_quality
from tools.profiling import profile_dataset
from validation.file_checks import list_excel_sheets, load_csv, load_excel

DATA = Path(__file__).resolve().parent.parent / "data"
XLSX = DATA / "synthetic_ckd_patients.xlsx"
CSV = DATA / "synthetic_ckd_patients.csv"


def test_demo_excel_has_two_sheets():
    assert list_excel_sheets(XLSX.name, XLSX.read_bytes()) == ["About", "Patients"]


def test_demo_excel_patients_sheet_matches_the_csv():
    from_excel = load_excel(XLSX.name, XLSX.read_bytes(), "Patients")
    from_csv = load_csv(CSV.name, CSV.read_bytes())
    pd.testing.assert_frame_equal(from_excel, from_csv)


def test_v1_tools_give_the_same_answers_on_excel_data():
    from_excel = load_excel(XLSX.name, XLSX.read_bytes(), "Patients")
    from_csv = load_csv(CSV.name, CSV.read_bytes())
    assert profile_dataset(from_excel) == profile_dataset(from_csv)
    assert assess_data_quality(from_excel) == assess_data_quality(from_csv)
