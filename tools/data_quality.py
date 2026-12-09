"""Tool 2: Data Quality Assessment.

Answers "Is this data clean enough to analyse?"
It only FINDS and REPORTS problems. It never fixes or deletes anything.
A human decides what to do with each flag.
"""

import pandas as pd

from tools.consistency import check_consistency
from tools.date_checks import check_dates, date_problem_summary
from tools.longitudinal import check_repeated_records, repeated_records_summary
from tools.standardisation import find_value_variants
from tools.variable_types import NUMBER_TYPES, columns_of_type, resolve_types

# V2 Step 4: NO disease-specific rules live in the code any more.
# V1 had CKD rules here (eGFR 0-200, ckd_stage G1-G5 ...). That only worked for
# one kind of study. Now the rules come ONLY from the user's data dictionary
# (validation/data_dictionary.py), as two simple inputs:
#   ranges  = {column: (lowest, highest)}      e.g. {"age": (0, 120)}
#   allowed = {column: [allowed values]}       e.g. {"sex": ["Male", "Female"]}
# No rules = the unexpected-values check is skipped, and we SAY it was skipped.
# (The old CKD rules now live in a file: data/synthetic_ckd_dictionary.csv)


def _row_number(index_value) -> int:
    """Turn pandas' row label into a row number a human expects.

    pandas counts rows from 0, so the first patient is row 0.
    People (and Excel) count from 1, so we add 1: the first patient is row 1.
    (In Excel the header is line 1, so patient row 1 is on Excel line 2.)
    """
    return int(index_value) + 1


def plural(count: int, word: str) -> str:
    """'1 row', '2 rows'. Small helper so the summary reads like normal English."""
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def check_missing(df: pd.DataFrame) -> dict:
    """Missing values per column: count and percentage."""
    result = {}
    for col in df.columns:
        n_missing = int(df[col].isna().sum())       # isna() = True where empty
        result[col] = {
            "count": n_missing,
            "percent": round(100 * n_missing / len(df), 1),
        }
    return result


def check_duplicates(df: pd.DataFrame) -> dict:
    """Rows that are exact copies of an earlier row."""
    # keep="first" -> the first copy is "original", later copies are "duplicates"
    is_dup = df.duplicated(keep="first")
    return {
        "count": int(is_dup.sum()),
        "row_numbers": [_row_number(i) for i in df.index[is_dup]],
    }


def _range_reason(value: float, low: float, high: float) -> str:
    """Plain words for WHY a number is unexpected. A missing limit is +/- infinity."""
    if value < low:
        return f"below the plausible minimum ({low:g})"
    return f"above the plausible maximum ({high:g})"


def check_unexpected(df: pd.DataFrame, ranges=None, allowed=None) -> list:
    """Numbers outside a plausible range, and categories not in the allowed list.

    ranges  = {column: (lowest, highest)}
    allowed = {column: [allowed values]}
    None = no rules, so nothing is checked.
    """
    ranges = ranges or {}
    allowed = allowed or {}
    problems = []

    for col, (low, high) in ranges.items():
        if col not in df.columns:
            continue                                 # rule for a column we don't have
        bad = df[(df[col] < low) | (df[col] > high)]
        for row_number, value in bad[col].items():
            problems.append({"column": col, "row_number": _row_number(row_number),
                             "value": float(value),
                             "reason": _range_reason(float(value), low, high)})

    for col, ok_values in allowed.items():
        if col not in df.columns:
            continue
        # notna() so that empty cells are not counted twice (they are "missing")
        bad = df[df[col].notna() & ~df[col].isin(ok_values)]
        for row_number, value in bad[col].items():
            problems.append({"column": col, "row_number": _row_number(row_number),
                             "value": str(value),
                             "reason": f"not one of {ok_values}"})
    return problems


def check_outliers(df: pd.DataFrame, variable_types: dict | None = None) -> dict:
    """Flag unusual numbers with the IQR rule (the same rule a box plot uses).

    IQR = Q3 - Q1 (the width of the middle half of the data).
    A value is a possible outlier if it is below Q1 - 1.5*IQR or above Q3 + 1.5*IQR.
    """
    # Only real measurements. An ID number or a 0/1 code cannot be an "outlier".
    result = {}
    for col in columns_of_type(resolve_types(df, variable_types), *NUMBER_TYPES):
        values = df[col].dropna()
        if values.empty:
            continue
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        flagged = values[(values < low) | (values > high)]
        result[col] = {
            "lower_limit": round(float(low), 2),
            "upper_limit": round(float(high), 2),
            "count": int(len(flagged)),
            "row_numbers": [_row_number(i) for i in flagged.index],
        }
    return result


def assess_data_quality(df: pd.DataFrame, variable_types: dict | None = None,
                        ranges: dict | None = None, allowed: dict | None = None,
                        rules: list | None = None) -> dict:
    """Run all eight checks and add a short plain-English summary.

    ranges / allowed: rules from the user's data dictionary (see
    validation/data_dictionary.py). None = no rules: this check is skipped.
    """
    missing = check_missing(df)
    duplicates = check_duplicates(df)
    unexpected = check_unexpected(df, ranges, allowed)
    rules_given = bool(ranges) or bool(allowed)
    outliers = check_outliers(df, variable_types)
    # Part A feedback, Step 1: the same value written in different ways (M / Male / male)
    variants = find_value_variants(df, variable_types, allowed)
    # Part A feedback, Step 2: unreadable, future, too old, or mixed-format dates
    dates = check_dates(df, variable_types)
    # Part A feedback, Step 3: the user's cross-column rules (None = no rules given)
    consistency = check_consistency(df, rules, variable_types)
    # Part A feedback, Step 4: repeat visits vs same-day duplicates / conflicts
    repeated = check_repeated_records(df, variable_types)

    summary = []
    for col, info in missing.items():
        if info["count"] > 0:
            summary.append(f"{col}: {plural(info['count'], 'missing value')} ({info['percent']}%).")
    if duplicates["count"] > 0:
        summary.append(f"{plural(duplicates['count'], 'duplicate row')} found.")
    summary.extend(repeated_records_summary(repeated))
    for p in unexpected:
        summary.append(f"{p['column']} = {p['value']} in row {p['row_number']} is {p['reason']}.")
    for col, info in outliers.items():
        if info["count"] > 0:
            summary.append(f"{col}: {plural(info['count'], 'possible outlier')} (IQR rule).")
    for g in variants:
        spellings = ", ".join(f"'{v}'" for v in g["variants"])
        summary.append(f"{g['column']}: {spellings} may be the same value, written in "
                       f"different ways (suggested: '{g['standard']}').")
    summary.extend(date_problem_summary(dates))
    for r in consistency:
        if r["n_broken"]:
            summary.append(f"Rule '{r['rule']}': {plural(r['n_broken'], 'row')} "
                           f"{'breaks' if r['n_broken'] == 1 else 'break'} it "
                           f"({r['description']}).")
    if not summary:
        summary.append("No data-quality problems found.")

    return {
        "missing_values": missing,
        "duplicates": duplicates,
        "unexpected_values": unexpected,
        # Were unexpected values checked at all? (only when the user gave rules)
        "unexpected_checked": rules_given,
        # Where the plausibility rules came from (shown on the page and in the report)
        "rules_source": "your data dictionary" if rules_given else "none (no rules were given)",
        "outliers": outliers,
        "value_variants": variants,
        "date_checks": dates,
        "consistency": consistency,
        "repeated_records": repeated,
        "rules_checked": bool(rules),
        "summary": summary,
        "note": "Problems are flagged for human review. No records were changed or removed. "
                "Row numbers count the first patient row as row 1."
                + ("" if rules_given else
                   " Unexpected values were not checked, because no plausible ranges or "
                   "allowed values were given (add a data dictionary to check them)."),
    }
