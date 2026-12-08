"""Cross-column rules (Part A feedback, Step 3): the user's own rules that link TWO columns.

The data dictionary (Step 3 of V2) checks ONE column at a time: "age is 0 to 120".
Some mistakes only show when you look at two columns together:

    discharge_date  must be on or after  admission_date
    age_at_diagnosis  must be at most  age
    pregnant  must not be  Yes          (only if sex = Male)

These rules come from the person who knows the study (the protocol), NOT from the
code. So they live in a small table that the user uploads or types in:

    rule                        column            check  compare_to       if_column  if_value
    Discharge after admission   discharge_date    >=     admission_date
    Diagnosis age not above age age_at_diagnosis  <=     age
    Men cannot be pregnant      pregnant          !=     Yes              sex        Male

- check:      one of  >=  >  <=  <  ==  !=
- compare_to: ANOTHER COLUMN name, or a FIXED VALUE (like Yes or 0)
- if_column / if_value: optional. The rule is only checked on rows where
  if_column equals if_value. Leave both empty to check every row.

This file only READS and CHECKS the rules table. Running the rules on the data
is in tools/consistency.py. No Streamlit, no AI, and the data is never changed.
"""

import io

import pandas as pd

from tools.date_checks import read_dates
from tools.variable_types import resolve_types

RULE_COLUMNS = ["rule", "column", "check", "compare_to", "if_column", "if_value"]

# The checks a user can choose, and how we say them in plain English:
# (words for DATES, words for NUMBERS and TEXT)
CHECKS = {
    ">=": ("must be on or after", "must be at least"),
    ">": ("must be after", "must be more than"),
    "<=": ("must be on or before", "must be at most"),
    "<": ("must be before", "must be less than"),
    "==": ("must be the same as", "must be equal to"),
    "!=": ("must not be the same as", "must not be"),
}
ORDER_CHECKS = (">=", ">", "<=", "<")          # need numbers or dates (an order)


class RulesError(Exception):
    """The rules file cannot be used at all. The message is shown to the user."""


def _blank(value) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value)) \
        or str(value).strip() == ""


def _text(value) -> str | None:
    return None if _blank(value) else str(value).strip()


# ---------------------------------------------------------------------------
# 1. An example to start from
# ---------------------------------------------------------------------------

def example_rules() -> pd.DataFrame:
    """Three typical rules, so the user sees the format. They edit the column names."""
    return pd.DataFrame([
        {"rule": "Discharge on or after admission", "column": "discharge_date", "check": ">=",
         "compare_to": "admission_date", "if_column": "", "if_value": ""},
        {"rule": "Age at diagnosis not above current age", "column": "age_at_diagnosis",
         "check": "<=", "compare_to": "age", "if_column": "", "if_value": ""},
        {"rule": "Male patients cannot be pregnant", "column": "pregnant", "check": "!=",
         "compare_to": "Yes", "if_column": "sex", "if_value": "Male"},
    ], columns=RULE_COLUMNS)


# ---------------------------------------------------------------------------
# 2. Read a rules file (CSV or the first sheet of an Excel file)
# ---------------------------------------------------------------------------

def read_rules_file(file_name: str, file_bytes: bytes) -> pd.DataFrame:
    """Read the uploaded file into a table. All cells are read as text."""
    try:
        if file_name.lower().endswith(".csv"):
            table = pd.read_csv(io.BytesIO(file_bytes), dtype=str)
        elif file_name.lower().endswith(".xlsx"):
            table = pd.read_excel(io.BytesIO(file_bytes), dtype=str, engine="openpyxl")
        else:
            raise RulesError("Please upload the rules as a .csv or .xlsx file.")
    except RulesError:
        raise
    except Exception as err:
        raise RulesError(f"The rules file could not be read: {err}")

    table.columns = [str(c).strip().lower().replace(" ", "_") for c in table.columns]
    missing = [c for c in ("column", "check", "compare_to") if c not in table.columns]
    if missing:
        raise RulesError(f"The rules file needs these headers: {missing}. "
                         f"Expected headers: {', '.join(RULE_COLUMNS)}")
    for name in RULE_COLUMNS:                 # optional headers -> empty
        if name not in table.columns:
            table[name] = None
    return table[RULE_COLUMNS]


# ---------------------------------------------------------------------------
# 3. Check each rule against the data, and turn it into a clean rule
# ---------------------------------------------------------------------------

def check_rules(table: pd.DataFrame, df: pd.DataFrame,
                variable_types: dict | None = None) -> tuple[list, list]:
    """Check every row of the rules table. Returns (rules, problems).

    rules    = [{"name", "column", "check", "compare_to", "compare_is_column",
                 "if_column", "if_value"}, ...]   only the rules that can be used
    problems = [("error" or "warning", message), ...]
               error = this rule cannot be used (it is left out)
    """
    types = resolve_types(df, variable_types)
    rules, problems = [], []

    for number, row in enumerate(table.to_dict("records"), start=1):
        col, check, compare = _text(row.get("column")), _text(row.get("check")), \
            _text(row.get("compare_to"))
        if not col and not check and not compare:
            continue                                      # empty line
        name = _text(row.get("rule")) or f"Rule {number}"
        where = f"Rule {number} ('{name}')"

        if not col or not check or not compare:
            problems.append(("error", f"{where}: column, check and compare_to are all needed."))
            continue
        if col not in df.columns:
            problems.append(("error", f"{where}: there is no column '{col}' in the data."))
            continue
        if check not in CHECKS:
            problems.append(("error", f"{where}: check '{check}' is not known. "
                                      f"Use one of: {' '.join(CHECKS)}"))
            continue

        compare_is_column = compare in df.columns
        if compare_is_column and compare == col:
            problems.append(("error", f"{where}: a column cannot be compared with itself."))
            continue

        # An order (>=, <...) needs numbers or dates ON BOTH SIDES of the same kind
        kind = _kind(types[col], df[col])
        if check in ORDER_CHECKS:
            if kind == "text":
                problems.append(("error", f"{where}: '{col}' holds text, so '{check}' cannot "
                                          "be used. Use == or != for text."))
                continue
            if compare_is_column and _kind(types[compare], df[compare]) != kind:
                problems.append(("error", f"{where}: '{col}' is a {kind} but '{compare}' is "
                                          f"a {_kind(types[compare], df[compare])}. "
                                          "Both sides must be the same kind."))
                continue
            if not compare_is_column and kind == "number" \
                    and pd.isna(pd.to_numeric(compare, errors="coerce")):
                problems.append(("error", f"{where}: '{compare}' is not a column name and "
                                          "not a number."))
                continue

        if kind == "date" and not compare_is_column \
                and read_dates(pd.Series([compare]))[0].isna().all():
            problems.append(("error", f"{where}: '{compare}' is not a column name and not a "
                                      "date (write dates like 2015-01-01)."))
            continue

        if_column, if_value = _text(row.get("if_column")), _text(row.get("if_value"))
        if (if_column is None) != (if_value is None):
            problems.append(("error", f"{where}: fill in both if_column and if_value, "
                                      "or leave both empty."))
            continue
        if if_column and if_column not in df.columns:
            problems.append(("error", f"{where}: there is no column '{if_column}' in the data."))
            continue

        if not compare_is_column and kind != "number" and check in ("==", "!="):
            seen = {str(v).strip().lower() for v in df[col].dropna().unique()}
            if compare.lower() not in seen:
                problems.append(("warning", f"{where}: the value '{compare}' does not appear "
                                            f"in '{col}'. Is it spelt the same way?"))
        rules.append({"name": name, "column": col, "check": check, "compare_to": compare,
                      "compare_is_column": compare_is_column, "kind": kind,
                      "if_column": if_column, "if_value": if_value})
    return rules, problems


def _kind(variable_type: str, series: pd.Series) -> str:
    """'date', 'number' or 'text': what kind of comparison a column allows."""
    if variable_type == "date":
        return "date"
    if pd.api.types.is_numeric_dtype(series):
        return "number"
    return "text"


def describe_rule(rule: dict) -> str:
    """One plain-English line: 'discharge_date must be on or after admission_date (if ...)'"""
    words = CHECKS[rule["check"]][0 if rule.get("kind") == "date" else 1]
    text = f"{rule['column']} {words} {rule['compare_to']}"
    if rule["if_column"]:
        text += f" (only where {rule['if_column']} = {rule['if_value']})"
    return text


def rules_as_table(rules: list) -> pd.DataFrame:
    """The saved rules as a table again (to show, edit, or put in the report)."""
    return pd.DataFrame([{"rule": r["name"], "column": r["column"], "check": r["check"],
                          "compare_to": r["compare_to"], "if_column": r["if_column"] or "",
                          "if_value": r["if_value"] or ""} for r in rules],
                        columns=RULE_COLUMNS)
