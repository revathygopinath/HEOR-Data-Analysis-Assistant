"""The analysis package (Part A feedback, Step 5): ONE zip file with everything
needed to check, repeat and archive an analysis.

Why? The reviewer asked for reproducibility. A PDF alone shows the RESULTS.
A reviewer also needs to see the DATA they came from, every DECISION, the
SETTINGS used, and be able to REPEAT the analysis and get the same answer.

What is inside the zip:

    README.txt                   what each file is, and how to repeat the analysis
    reproduce.py                 rebuilds the analysis copy and checks it is identical
    1_data/original/<file>       the uploaded file, byte for byte (never changed)
    1_data/analysis_copy.csv     the data that was analysed (original + approved changes)
    2_log/decision_log.xlsx      every decision, in order (also as .csv)
    2_log/analysis_log.json      the full record: version, fingerprints, settings,
                                 checks run, results summary, changes, decisions
    3_settings/                  variable types, data dictionary, cross-column rules,
                                 approved changes (exactly what the app used)
    4_results/results.xlsx       data-quality and descriptive results, one sheet each,
                                 including Table 1 and missing data (Part B)
    5_report/report.pdf          the PDF report
    5_report/report.docx         the editable Word report (Part B Step 3)

Like every file in tools/: plain Python, no Streamlit, no AI. Nothing is changed.
"""

import io
import json
import platform
import zipfile
from datetime import datetime

import pandas as pd

from config.settings import APP_NAME, APP_VERSION
from tools.analysis_copy import apply_changes
from tools.data_quality import assess_data_quality
from tools.decision_log import fingerprint, log_as_table, log_to_excel
from tools.baseline_table import make_baseline_table, one_row_per_patient
from tools.descriptive_stats import describe_dataset
from tools.export import comparison_sections, table_sections
from tools.group_comparison import (BOOT_METHOD, CONFIDENCE, SKEW_LIMIT, T_METHOD,
                                    WILSON_METHOD)
from tools.group_tests import SMD_LIMIT, group_tests
from tools.missing_data import (GROUP_GAP_POINTS, HANDLING_STATEMENT, HIGH_MISSING_PERCENT,
                                MIN_GROUP_SIZE, missing_data_summary)
from tools.report import LIMITATIONS, METHODS
from tools.variable_types import resolve_types
from validation.consistency_rules import rules_as_table
from validation.data_dictionary import dictionary_as_table, dictionary_to_rules

CHECKS_RUN = [
    "missing values", "exact duplicate rows", "unexpected values (data dictionary)",
    "possible outliers (IQR rule)", "same value written differently",
    "dates (unreadable, future, before 1900, mixed formats)", "cross-column rules",
    "repeat visits vs same-day duplicates/conflicts",
]

# Part B Step 4: the analyses run (each later Part B step adds its own line here)
ANALYSES_RUN = [
    "Table 1: baseline characteristics, one row per patient (Part B Step 1)",
    "missing data per variable for the Table 1 patients, with flags (Part B Step 2)",
    # Part B Step 7: the group comparison line is added when the analyst picks a group
]


def analysis_copy_csv(copy: pd.DataFrame) -> bytes:
    """The analysis copy as CSV bytes, ALWAYS written the same way, so its fingerprint
    can be checked later. The first column 'row' is the row number in the original
    file (excluded rows keep their numbers, so 'row 4' always means the same patient).
    lineterminator="\\n": the same bytes on Windows, Mac and Linux."""
    table = copy.copy()
    table.insert(0, "row", [int(i) + 1 for i in table.index])
    return table.to_csv(index=False, lineterminator="\n").encode("utf-8")


def _results_excel(copy: pd.DataFrame, quality: dict, described: dict,
                   part_b_tables: list | None = None) -> bytes:
    """All results as one Excel file, one sheet per table (uses openpyxl).
    part_b_tables: the Part B Sections (Table 1, missing data ...), added at the end."""
    sheets = {
        "Summary": pd.DataFrame({"data-quality summary": quality["summary"]}),
        "Missing values": pd.DataFrame(
            [{"column": c, "missing": m["count"], "percent": m["percent"]}
             for c, m in quality["missing_values"].items()]),
        "Outliers (IQR)": pd.DataFrame(
            [{"column": c, "lower_limit": o["lower_limit"], "upper_limit": o["upper_limit"],
              "count": o["count"], "rows": ", ".join(map(str, o["row_numbers"]))}
             for c, o in quality["outliers"].items()]),
        "Cross-column rules": pd.DataFrame(
            [{k: r[k] for k in ("rule", "description", "n_rows_checked", "n_not_checked",
                                "n_broken")} | {"rows": ", ".join(map(str, r["rows"]))}
             for r in quality["consistency"]]),
        "Numeric summary": pd.DataFrame(described["numeric_summary"]).T.rename_axis("variable"),
        # Review fix A-4: now per patient, like Table 1 (it counted ROWS before)
        "Category summary": pd.DataFrame(described["baseline_table"]),
    }
    for section in part_b_tables or []:
        sheets[section.sheet] = section.table
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, table in sheets.items():
            if table.empty:
                table = pd.DataFrame({"note": ["nothing to show"]})
            table.to_excel(writer, sheet_name=name,
                           index=name == "Numeric summary")      # keep the variable names
    return buffer.getvalue()


def build_analysis_package(original: pd.DataFrame, dataset_name: str,
                           original_file: tuple[str, bytes] | None = None,
                           sheet: str | None = None,
                           changes: list | None = None, decisions: list | None = None,
                           variable_types: dict | None = None, dictionary: dict | None = None,
                           rules: list | None = None, report_pdf: bytes | None = None,
                           report_docx: bytes | None = None,
                           created: datetime | None = None,
                           compare_by: str | None = None,
                           show_p_values: bool = False) -> bytes:
    """Build the zip and return it as bytes (Streamlit offers bytes as a download).

    original_file: (file name, bytes) as uploaded. None = we save the table as CSV instead.
    created: the time written in the log (tests pass a fixed time).
    compare_by, show_p_values (Part B Step 7): the group comparison chosen for the report.
    """
    changes, decisions = changes or [], decisions or []
    created = created or datetime.now()
    copy = apply_changes(original, changes)
    if original_file is None:                     # e.g. in tests: no uploaded file kept
        original_file = ("original.csv",
                         original.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    file_name, file_bytes = original_file
    copy_bytes = analysis_copy_csv(copy)

    ranges, allowed = dictionary_to_rules(dictionary)
    quality = assess_data_quality(copy, variable_types, ranges, allowed, rules)
    # Review fix A-4: summaries use the same patients as Table 1 (each patient once)
    described = describe_dataset(one_row_per_patient(copy, variable_types)[0], variable_types)
    # Part B: Table 1 and missing data, for the SAME analysis copy (no group split)
    table1 = make_baseline_table(copy, variable_types, dictionary=dictionary)
    missing = missing_data_summary(copy, variable_types, dictionary=dictionary)
    part_b_tables = table_sections(copy, variable_types, dictionary=dictionary)
    analyses_run = list(ANALYSES_RUN)
    comparison_log = None
    if compare_by:                       # Part B Step 7: same analysis copy, same rules
        part_b_tables += comparison_sections(copy, compare_by, variable_types, dictionary,
                                             show_p_values)
        tests = group_tests(copy, compare_by, variable_types, dictionary)
        analyses_run.append(f"group comparison by {compare_by}: 95% CIs, differences and "
                            "SMD" + (", tests and p-values" if show_p_values else "")
                            + " (Part B Steps 5-7)")
        comparison_log = {
            "group_by": compare_by,
            "groups_compared": tests["groups_compared"],
            "ci_methods": {"numbers": f"{T_METHOD}; {BOOT_METHOD} if |skewness| > "
                                      f"{SKEW_LIMIT}", "percentages": WILSON_METHOD,
                           "confidence": CONFIDENCE},
            "smd_notable_above": SMD_LIMIT,
            "notable_variables": tests["notable"],
            "p_values_shown": show_p_values,
            "tests": ({t["variable"]: {"test": t["test"], "reason": t["reason"],
                                       "p_value": t["p_value"]} for t in tests["results"]}
                      if show_p_values else "not shown (analyst's choice)"),
        }

    files = {
        f"1_data/original/{file_name}": file_bytes,
        "1_data/analysis_copy.csv": copy_bytes,
        "3_settings/approved_changes.json": json.dumps(changes, indent=2).encode("utf-8"),
        "3_settings/variable_types.csv": pd.DataFrame(
            list(resolve_types(original, variable_types).items()),
            columns=["column", "type"]).to_csv(index=False).encode("utf-8"),
        "4_results/results.xlsx": _results_excel(copy, quality, described, part_b_tables),
    }
    if dictionary:
        files["3_settings/data_dictionary.csv"] = \
            dictionary_as_table(dictionary).to_csv(index=False).encode("utf-8")
    if rules:
        files["3_settings/cross_column_rules.csv"] = \
            rules_as_table(rules).to_csv(index=False).encode("utf-8")
    if decisions:
        files["2_log/decision_log.xlsx"] = log_to_excel(decisions)
        files["2_log/decision_log.csv"] = log_as_table(decisions).to_csv().encode("utf-8")
    if report_pdf:
        files["5_report/report.pdf"] = report_pdf
    if report_docx:
        files["5_report/report.docx"] = report_docx

    log = {
        "app": APP_NAME, "version": APP_VERSION,
        "created": created.strftime("%Y-%m-%d %H:%M:%S"),
        "software": {"python": platform.python_version(), "pandas": pd.__version__},
        "dataset": {"name": dataset_name, "file": file_name, "sheet": sheet,
                    "sha256": fingerprint(file_bytes),
                    "rows": int(len(original)), "columns": int(len(original.columns))},
        "analysis_copy": {"rows": int(len(copy)), "sha256": fingerprint(copy_bytes),
                          "n_approved_changes": len(changes)},
        "variable_types": resolve_types(original, variable_types),
        "variable_types_source": "confirmed by the user" if variable_types else "guessed by Python",
        "data_dictionary_given": bool(dictionary),
        "cross_column_rules": [r["name"] for r in rules or []],
        "checks_run": CHECKS_RUN,
        "settings": {"date_format": "day/month/year for dates like 05/03/2021",
                     "earliest_date": "1900-01-01", "outlier_rule": "Q1 - 1.5 x IQR, Q3 + 1.5 x IQR"},
        "data_quality_summary": quality["summary"],
        # Part B Step 4: what was analysed and HOW (methods + assumptions a reviewer checks)
        "analyses_run": analyses_run,
        "baseline_table": {
            "rule": table1["baseline_rule"],
            "n_patients": table1["n_patients"], "n_rows": table1["n_rows_in_file"],
            "statistics": "numbers: mean (SD), median [Q1, Q3]; categories: n (%) of "
                          "patients with a value; 1 decimal, 5 rounded up"},
        "missing_data": {
            "handling": HANDLING_STATEMENT,
            "complete_data": missing["complete"],
            "missing_by_variable": {v["variable"]: {"missing": v["missing"],
                                                    "percent": v["percent"]}
                                    for v in missing["variables"]},
            "flags": missing["flags"],
            "flag_rules": {"high_missing_percent": HIGH_MISSING_PERCENT,
                           "group_gap_points": GROUP_GAP_POINTS,
                           "min_group_size": MIN_GROUP_SIZE}},
        "group_comparison": comparison_log or "not run",
        "outputs": sorted(list(files) + ["2_log/analysis_log.json", "README.txt",
                                         "reproduce.py"]),
        "approved_changes": changes,
        "decisions": decisions,
        "methods": METHODS,
        "limitations": LIMITATIONS,
    }
    files["2_log/analysis_log.json"] = json.dumps(log, indent=2, default=str).encode("utf-8")
    files["README.txt"] = _readme(log, sorted(files)).encode("utf-8")
    files["reproduce.py"] = REPRODUCE_SCRIPT.encode("utf-8")

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(files):
            zf.writestr(path, files[path])
    return buffer.getvalue()


def _readme(log: dict, paths: list) -> str:
    d, c = log["dataset"], log["analysis_copy"]
    return f"""{log['app']} analysis package
Made with {log['app']} version {log['version']} on {log['created']}.
Exploratory, preliminary analysis. Synthetic or de-identified data only. Not clinical advice.

DATA
  File:      {d['file']}{f" (sheet: {d['sheet']})" if d['sheet'] else ''}
  Size:      {d['rows']} rows, {d['columns']} columns
  SHA-256:   {d['sha256']}
  Analysed:  {c['rows']} rows, after {c['n_approved_changes']} approved change(s)
  SHA-256 of 1_data/analysis_copy.csv: {c['sha256']}

A SHA-256 fingerprint changes completely if even one character of a file changes.
If your copy of the original file has the same fingerprint, it is the same file.

FILES IN THIS PACKAGE
""" + "\n".join(f"  {p}" for p in paths + ["README.txt", "reproduce.py"]) + """

HOW TO REPEAT THE ANALYSIS
  1. Unzip this package into a NEW folder inside the SHREE project folder,
     for example  heor_assistant/packages/my_analysis/
  2. Open a terminal in the project folder (heor_assistant) and run:
         python packages/my_analysis/reproduce.py
  It loads the original file, applies the approved changes in 3_settings/approved_changes.json,
  and checks that the result is IDENTICAL to 1_data/analysis_copy.csv (same SHA-256).
"""


# The script that goes INTO the zip. It uses SHREE's own functions, so it
# repeats exactly what the app did (same file reading, same changes).
REPRODUCE_SCRIPT = '''"""Repeat a SHREE analysis and check the result is identical.

Unzip the package into a folder inside the SHREE project, e.g. packages/my_analysis/,
then run this from the project folder (heor_assistant):
    python packages/my_analysis/reproduce.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd()))          # SHREE's code: tools/, validation/ ...

from tools.analysis_copy import apply_changes
from tools.analysis_package import analysis_copy_csv
from tools.decision_log import fingerprint
from validation.file_checks import load_table

log = json.loads((HERE / "2_log" / "analysis_log.json").read_text(encoding="utf-8"))
changes = json.loads((HERE / "3_settings" / "approved_changes.json").read_text(encoding="utf-8"))
original_bytes = (HERE / "1_data" / "original" / log["dataset"]["file"]).read_bytes()

print(f"Made with {log['app']} {log['version']} on {log['created']}")
same_file = fingerprint(original_bytes) == log["dataset"]["sha256"]
print("1. Original file unchanged:      ", "YES" if same_file else "NO - the file was changed!")

original = load_table(log["dataset"]["file"], original_bytes, log["dataset"]["sheet"])
copy = apply_changes(original, changes)
same_copy = fingerprint(analysis_copy_csv(copy)) == log["analysis_copy"]["sha256"]
print(f"2. Applied {len(changes)} approved change(s): {len(copy)} rows")
print("3. Analysis copy is identical:   ", "YES" if same_copy else "NO - the result differs!")
sys.exit(0 if same_file and same_copy else 1)
'''
