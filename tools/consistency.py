"""Run the user's cross-column rules on the data (Part A feedback, Step 3).

The rules themselves are read and checked in validation/consistency_rules.py.
Here we only APPLY them and report the rows that break a rule.

How one rule is checked, for example  discharge_date >= admission_date:
  1. Pick the rows to check: all rows, or only rows where if_column = if_value
  2. Leave out rows where either side is EMPTY (or not a readable date):
     we cannot say they break the rule, so we count them as "not checked"
  3. Compare the two sides. Rows where the comparison is False break the rule.

Dates are read with tools/date_checks.read_dates (same rules as Step 2), and
numbers with pd.to_numeric. Text is compared without upper/lower case and spaces,
so "yes" = "Yes " (the same idea as Step 1).

Like every file in tools/: plain Python, no Streamlit, no AI.
It only FINDS. It never changes the data.
"""

import operator

import pandas as pd

from tools.date_checks import read_dates
from tools.variable_types import resolve_types
from validation.consistency_rules import describe_rule

MAX_EXAMPLES = 5        # how many example rows to show per rule

_COMPARE = {">=": operator.ge, ">": operator.gt, "<=": operator.le, "<": operator.lt,
            "==": operator.eq, "!=": operator.ne}


def _as_values(series: pd.Series, kind: str) -> pd.Series:
    """Turn one side into something we can compare: dates, numbers or clean text."""
    if kind == "date":
        return read_dates(series)[0]
    if kind == "number":
        return pd.to_numeric(series, errors="coerce")
    return series.map(lambda v: None if pd.isna(v) else str(v).strip().lower())


def _kind(types: dict, df: pd.DataFrame, col: str) -> str:
    if types[col] == "date":
        return "date"
    return "number" if pd.api.types.is_numeric_dtype(df[col]) else "text"


def _matches(series: pd.Series, value: str) -> pd.Series:
    """Rows where a column equals a value (for if_column = if_value)."""
    if pd.api.types.is_numeric_dtype(series):
        return series == pd.to_numeric(value, errors="coerce")
    return series.astype(str).str.strip().str.lower() == value.strip().lower()


def check_rule(df: pd.DataFrame, rule: dict, variable_types: dict | None = None) -> dict:
    """Apply one rule. Returns what happened, with row numbers counted from 1."""
    types = resolve_types(df, variable_types)
    col, compare = rule["column"], rule["compare_to"]
    kind = _kind(types, df, col)

    left = _as_values(df[col], kind)
    if rule["compare_is_column"]:
        right = _as_values(df[compare], kind)
    else:
        right = _as_values(pd.Series([compare] * len(df), index=df.index), kind)

    applies = _matches(df[rule["if_column"]], rule["if_value"]) if rule["if_column"] \
        else pd.Series(True, index=df.index)
    can_check = applies & left.notna() & right.notna()
    ok = _COMPARE[rule["check"]](left[can_check], right[can_check])
    broken_index = ok.index[~ok.astype(bool)]

    examples = []
    for i in broken_index[:MAX_EXAMPLES]:
        example = {"row": int(i) + 1, col: _show(df.at[i, col])}
        if rule["compare_is_column"]:
            example[compare] = _show(df.at[i, compare])
        if rule["if_column"]:
            example[rule["if_column"]] = _show(df.at[i, rule["if_column"]])
        examples.append(example)

    return {
        "rule": rule["name"],
        "description": describe_rule(rule),
        "column": col,
        "n_rows_checked": int(can_check.sum()),
        "n_not_checked": int((applies & ~can_check).sum()),     # an empty side
        "n_broken": int(len(broken_index)),
        "rows": [int(i) + 1 for i in broken_index],
        "examples": examples,
    }


def check_consistency(df: pd.DataFrame, rules: list | None,
                      variable_types: dict | None = None) -> list[dict]:
    """Apply every rule. No rules (None or []) -> [] (nothing checked)."""
    return [check_rule(df, rule, variable_types) for rule in rules or []]


def _show(value) -> str:
    return "(empty)" if pd.isna(value) else str(value)
