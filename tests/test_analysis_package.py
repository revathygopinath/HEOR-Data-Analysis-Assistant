"""Tests for Part A feedback, Step 5: a stronger decision log and the analysis package.

The most important test: unzip the package, run its reproduce.py, and check it
says the analysis copy is IDENTICAL (same SHA-256 fingerprint).
"""

import io
import json
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from config.settings import APP_VERSION
from tools.analysis_copy import make_change
from tools.analysis_package import analysis_copy_csv, build_analysis_package
from tools.decision_log import fingerprint, make_entry
from validation.consistency_rules import check_rules

PROJECT = Path(__file__).resolve().parent.parent
DF = pd.DataFrame({
    "patient_id": ["P1", "P2", "P3", "P4"],
    "age": [40, 50, 150, 60],
    "sex": ["Male", "Female", "M", "Female"],
})
CSV_BYTES = DF.to_csv(index=False).encode("utf-8")
CHANGES = [make_change("set_missing", [3], "age", issue="age 150"),
           make_change("replace_value", [3], "sex", new_value="Male", issue="M")]
DECISIONS = [make_entry("Setup", "Loaded demo.csv"),
             make_entry("Applied", "age 150", "Set age to missing in row 3.", [3], "typo")]


def package(**kwargs) -> zipfile.ZipFile:
    data = build_analysis_package(
        DF, "demo.csv", original_file=("demo.csv", CSV_BYTES), changes=CHANGES,
        decisions=DECISIONS, report_pdf=b"%PDF-fake", created=datetime(2026, 12, 9, 10, 0),
        **kwargs)
    return zipfile.ZipFile(io.BytesIO(data))


# ---- 1. The fingerprint ----

def test_fingerprint_changes_when_one_character_changes():
    assert fingerprint(b"age,40") != fingerprint(b"age,41")
    assert fingerprint(b"age,40") == fingerprint(b"age,40")
    assert len(fingerprint(b"x")) == 64


# ---- 2. What is inside the zip ----

def test_package_has_all_parts():
    names = set(package().namelist())
    for expected in ("README.txt", "reproduce.py", "1_data/original/demo.csv",
                     "1_data/analysis_copy.csv", "2_log/decision_log.xlsx",
                     "2_log/analysis_log.json", "3_settings/approved_changes.json",
                     "3_settings/variable_types.csv", "4_results/results.xlsx",
                     "5_report/report.pdf"):
        assert expected in names


def test_original_file_is_kept_byte_for_byte():
    assert package().read("1_data/original/demo.csv") == CSV_BYTES


def test_analysis_log_records_version_fingerprints_and_changes():
    log = json.loads(package().read("2_log/analysis_log.json"))
    assert log["app"] == "SHREE" and log["version"] == APP_VERSION
    assert log["created"] == "2026-12-09 10:00:00"
    assert log["dataset"]["sha256"] == fingerprint(CSV_BYTES)
    assert log["dataset"]["rows"] == 4
    assert log["analysis_copy"]["n_approved_changes"] == 2
    assert [d["decision"] for d in log["decisions"]] == ["Setup", "Applied"]
    assert len(log["checks_run"]) == 8


def test_analysis_copy_has_the_changes_and_row_numbers():
    copy = pd.read_csv(io.BytesIO(package().read("1_data/analysis_copy.csv")))
    row3 = copy[copy["row"] == 3].iloc[0]
    assert pd.isna(row3["age"]) and row3["sex"] == "Male"


def test_results_excel_has_the_sheets():
    xlsx = pd.ExcelFile(io.BytesIO(package().read("4_results/results.xlsx")))
    # Part B Step 4: "Baseline table" (rows) renamed; Table 1 and Missing data added
    assert xlsx.sheet_names == ["Summary", "Missing values", "Outliers (IQR)",
                                "Cross-column rules", "Numeric summary",
                                "Baseline (all rows)", "Table 1", "Missing data"]


def test_rules_are_included_when_given():
    rules, _ = check_rules(pd.DataFrame([{"rule": "r", "column": "age", "check": "<=",
                                          "compare_to": "120"}]), DF)
    assert "3_settings/cross_column_rules.csv" in package(rules=rules).namelist()


# ---- 3. reproduce.py really repeats the analysis ----

def run_reproduce(tmp_path, zf):
    folder = tmp_path / "my_analysis"
    zf.extractall(folder)
    return subprocess.run([sys.executable, str(folder / "reproduce.py")], cwd=PROJECT,
                          capture_output=True, text=True)


def test_reproduce_script_says_identical(tmp_path):
    result = run_reproduce(tmp_path, package())
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Analysis copy is identical:    YES" in result.stdout


def test_reproduce_script_notices_a_changed_file(tmp_path):
    folder = tmp_path / "my_analysis"
    package().extractall(folder)
    original = folder / "1_data" / "original" / "demo.csv"
    original.write_bytes(original.read_bytes().replace(b"150", b"151"))   # someone edits it
    result = subprocess.run([sys.executable, str(folder / "reproduce.py")], cwd=PROJECT,
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert "NO - the file was changed!" in result.stdout


def test_reproduce_works_for_an_excel_sheet(tmp_path):
    xlsx = PROJECT / "data" / "synthetic_ckd_patients.xlsx"
    from validation.file_checks import load_table
    original = load_table(xlsx.name, xlsx.read_bytes(), "Patients")
    data = build_analysis_package(original, "x", original_file=(xlsx.name, xlsx.read_bytes()),
                                  sheet="Patients",
                                  changes=[make_change("exclude_rows", [1, 2], issue="test")])
    result = run_reproduce(tmp_path, zipfile.ZipFile(io.BytesIO(data)))
    assert result.returncode == 0, result.stdout + result.stderr


# ---- 4. The decision log now records the setup too ----

def test_saving_rules_and_types_is_logged():
    at = AppTest.from_file("../pages/3_Data_Dictionary.py")
    at.session_state["dataset"] = DF
    at.session_state["dataset_name"] = "demo.csv"
    rules, _ = check_rules(pd.DataFrame([{"rule": "Age limit", "column": "age", "check": "<=",
                                          "compare_to": "120"}]), DF)
    at.session_state["consistency_rules"] = ("demo.csv", rules)
    at.run()
    next(b for b in at.button if b.label == "Save rules").click().run()
    _, log = at.session_state["decision_log"]
    assert log[-1]["decision"] == "Setup"
    assert log[-1]["issue"] == "Cross-column rules saved"
    assert log[-1]["action"] == "age must be at most 120"


def test_analysis_copy_csv_is_the_same_on_every_computer():
    # "\n" line endings always, so Windows and Linux give the same fingerprint
    assert b"\r\n" not in analysis_copy_csv(DF)


# ---- 5. Part B Step 4: the package also records the Part B analyses ----
# DF has 4 patients (one row each). The approved change sets age 150 (row 3) to
# missing, so in the ANALYSIS COPY: age is missing for 1 of 4 patients = 25.0%,
# and 3 of 4 patients (75.0%) have complete data.

def test_package_has_the_word_report_when_given():
    names = package(report_docx=b"PK-fake-docx").namelist()
    assert "5_report/report.docx" in names
    assert "5_report/report.docx" not in package().namelist()      # only when given


def test_log_records_table1_and_missing_data():
    log = json.loads(package().read("2_log/analysis_log.json"))
    assert log["version"] == APP_VERSION == "2.2.0"
    assert len(log["analyses_run"]) == 2
    assert log["baseline_table"]["n_patients"] == 4
    assert "One row per patient" in log["baseline_table"]["rule"]
    assert log["missing_data"]["missing_by_variable"]["age"] == {"missing": 1, "percent": 25.0}
    assert log["missing_data"]["complete_data"]["n"] == 3
    assert log["missing_data"]["complete_data"]["percent"] == 75.0
    assert "no imputation" in log["missing_data"]["handling"]
    assert log["missing_data"]["flag_rules"] == {"high_missing_percent": 20.0,
                                                 "group_gap_points": 10.0,
                                                 "min_group_size": 10}
    # 25.0% is 20% or more, so the flag is written in the log too
    assert log["missing_data"]["flags"][0].startswith("age: 1 of 4 patients (25.0%)")


def test_log_lists_every_output_file():
    zf = package(report_docx=b"PK-fake-docx")
    log = json.loads(zf.read("2_log/analysis_log.json"))
    assert log["outputs"] == sorted(zf.namelist())


def test_table1_in_results_uses_the_analysis_copy():
    table1 = pd.read_excel(io.BytesIO(package().read("4_results/results.xlsx")),
                           sheet_name="Table 1").fillna("")
    mean_row = table1[table1["Characteristic"].str.strip() == "Mean (SD)"].iloc[0]
    assert mean_row["Overall (N=4)"] == "50.0 (10.0)"       # 40, 50, 60 (150 set to missing)
