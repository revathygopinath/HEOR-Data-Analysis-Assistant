"""Explain each data-quality issue: why it matters, how it changes results,
and what could be done.

Tool 2 (data_quality.py) FINDS problems. This file EXPLAINS them, one by one:

  1. why it matters   -> a fixed sentence (a "template") with the real values filled in
  2. impact           -> Python calculates the results WITH and WITHOUT the
                         problem rows, side by side (for example mean age 61.2 vs 58.9)
  3. possible actions -> a fixed list for each kind of issue (check the source,
                         mark as missing, exclude, keep as it is ...)

Nothing here is decided by an AI. The AI may later REWORD this in nicer English,
but every number it writes is checked against these Python results.

Like every file in tools/: no Streamlit, no AI, and the data is NEVER changed.
"Without" results are calculated on a temporary copy. Nothing is applied yet:
applying an action comes in the next step (the analysis copy).
"""

import pandas as pd

from tools.analysis_copy import make_change
from tools.data_quality import assess_data_quality, plural
from tools.variable_types import GROUP_TYPES, NUMBER_TYPES, resolve_types

MAX_IMPACT_COLUMNS = 3        # duplicates: show the effect on at most 3 number columns

# ---------------------------------------------------------------------------
# The fixed lists of possible actions (templates). The analyst chooses.
# ---------------------------------------------------------------------------
ACTIONS = {
    "check_source": "Check the source record (case report form or database) for the real value.",
    "set_missing": "Mark the value as missing, so it is left out of the calculations.",
    "exclude_row": "Exclude this patient row from the analysis.",
    "exclude_duplicates": "Exclude the repeated rows and keep the first copy.",
    "check_duplicates": "Check the source: is this the same patient entered twice, or two "
                        "different patients with the same values?",
    "keep": "Keep it as it is, if it is real, and note this in the report.",
    "keep_missing": "Keep the values missing. The calculations already leave them out.",
}


def _without_rows(df: pd.DataFrame, row_numbers: list) -> pd.DataFrame:
    """A temporary copy without some rows. Row numbers start at 1 (row 1 = index 0)."""
    return df.drop(index=[r - 1 for r in row_numbers if (r - 1) in df.index])


def _show(value) -> str:
    """250.0 -> "250", 7.5 -> "7.5", "Female" -> "Female" (for titles)."""
    return f"{value:g}" if isinstance(value, float) else str(value)


def _round(x) -> float | None:
    return None if pd.isna(x) else round(float(x), 2)


def number_impact(values_with: pd.Series, values_without: pd.Series) -> list[dict]:
    """n, mean, median and SD with and without the problem rows, side by side."""
    a, b = values_with.dropna(), values_without.dropna()
    rows = [{"statistic": "n", "with": int(len(a)), "without": int(len(b))}]
    for name, f in (("mean", pd.Series.mean), ("median", pd.Series.median),
                    ("SD", pd.Series.std)):
        rows.append({"statistic": name,
                     "with": _round(f(a)) if len(a) else None,       # None = no values
                     "without": _round(f(b)) if len(b) else None})
    return rows


def category_impact(values_with: pd.Series, values_without: pd.Series) -> list[dict]:
    """Count and % of each category with and without the problem rows."""
    a, b = values_with.dropna(), values_without.dropna()
    rows = []
    for level in sorted(set(a.unique()) | set(b.unique()), key=str):
        ca, cb = int((a == level).sum()), int((b == level).sum())
        rows.append({"statistic": f"{level} n (%)",
                     "with": f"{ca} ({round(100 * ca / len(a), 1) if len(a) else 0}%)",
                     "without": f"{cb} ({round(100 * cb / len(b), 1) if len(b) else 0}%)"})
    return rows


def _suggest_replacement(value, allowed: list):
    """For a text value not in the allowed list, a SIMPLE guess at what was meant.
    "Female" -> "F" if F is allowed (same first letter, ignoring upper/lower case).
    This is plain text matching, not AI. The analyst decides."""
    text = str(value).strip().lower()
    for option in allowed:
        option_text = str(option).strip().lower()
        if text == option_text or (text and option_text and text[0] == option_text[0]):
            return option
    return None


# ---------------------------------------------------------------------------
# One function per kind of issue
# ---------------------------------------------------------------------------

def _unexpected_issue(df, problem, types, allowed) -> dict:
    col, row, value = problem["column"], problem["row_number"], problem["value"]
    without = _without_rows(df, [row])
    is_number = types.get(col) in NUMBER_TYPES and pd.api.types.is_numeric_dtype(df[col])

    if is_number:
        why = (f"{col} = {value:g} in row {row} is {problem['reason']} from your data "
               "dictionary. A value like this is usually a typing error or a different "
               "unit. If it stays, it pulls the mean and SD of this column.")
        impact = number_impact(df[col], without[col])
        actions = ["check_source", "set_missing", "exclude_row", "keep"]
        replace_with = None
    else:
        options = allowed.get(col, [])
        replace_with = _suggest_replacement(value, options)
        why = (f"{col} = '{value}' in row {row} is not in your allowed list {options}. "
               "It may be another spelling of an allowed value, or an unexpected code. "
               "If it stays, it is counted as a separate group.")
        impact = category_impact(df[col], without[col])
        actions = ["check_source", "set_missing", "exclude_row", "keep"]

    issue = {"kind": "unexpected value", "column": col, "row_numbers": [row],
             "title": f"{col}: unexpected value {_show(value)} (row {row})",
             "why": why, "impact": impact, "actions": [ACTIONS[a] for a in actions]}
    if replace_with is not None:
        issue["actions"].insert(1, f"Replace '{value}' with '{replace_with}' "
                                   f"(it may be another spelling of '{replace_with}').")
        issue["replace_with"] = replace_with
    return issue


def _outlier_issue(df, col, info) -> dict:
    rows = info["row_numbers"]
    without = _without_rows(df, rows)
    return {
        "kind": "possible outlier", "column": col, "row_numbers": rows,
        "title": f"{col}: {plural(len(rows), 'possible outlier')} (rows "
                 f"{', '.join(str(r) for r in rows)})",
        "why": (f"{plural(len(rows), 'value')} of {col} "
                f"{'is' if len(rows) == 1 else 'are'} far from the other values (outside "
                f"{info['lower_limit']} to {info['upper_limit']}, the IQR rule). This can be "
                "a data error, or a real but unusual patient. Extreme values move the mean "
                "and SD much more than the median."),
        "impact": number_impact(df[col], without[col]),
        "actions": [ACTIONS[a] for a in ("check_source", "keep", "set_missing", "exclude_row")],
    }


def _duplicate_issue(df, duplicates, types) -> dict:
    rows = duplicates["row_numbers"]
    without = _without_rows(df, rows)
    impact = [{"statistic": "rows", "with": int(len(df)), "without": int(len(without))}]
    # Show the effect on the number columns where the mean actually changes
    shown = 0
    for col in [c for c, t in types.items() if t in NUMBER_TYPES]:
        before, after = _round(df[col].mean()), _round(without[col].mean())
        if before != after and shown < MAX_IMPACT_COLUMNS:
            impact.append({"statistic": f"mean {col}", "with": before, "without": after})
            shown += 1
    return {
        "kind": "duplicate rows", "column": None, "row_numbers": rows,
        "title": f"{plural(len(rows), 'duplicate row')} (rows {', '.join(str(r) for r in rows)})",
        "why": (f"{plural(len(rows), 'row')} {'is an exact copy' if len(rows) == 1 else 'are exact copies'} "
                "of an earlier row. The same patient may be counted twice, so counts and "
                "percentages can be too high."),
        "impact": impact,
        "actions": [ACTIONS[a] for a in ("check_duplicates", "exclude_duplicates", "keep")],
    }


def _missing_issue(df, col, info, types) -> dict:
    n_used = int(df[col].notna().sum())
    return {
        "kind": "missing values", "column": col, "row_numbers": [],
        "title": f"{col}: {plural(info['count'], 'missing value')} ({info['percent']}%)",
        "why": (f"{info['count']} of {len(df)} rows ({info['percent']}%) have no value for "
                f"{col}. Results for {col} use only the {n_used} rows with a value. If the "
                "missing values are not random (for example, sicker patients are missing "
                "more often), the results may be biased."),
        "impact": [{"statistic": f"rows used for {col}", "with": int(len(df)), "without": n_used}],
        "actions": [ACTIONS[a] for a in ("check_source", "keep_missing")],
    }


# ---------------------------------------------------------------------------
# The main function: all issues, in a sensible order for review
# ---------------------------------------------------------------------------

def explain_quality_issues(df: pd.DataFrame, variable_types: dict | None = None,
                           ranges: dict | None = None, allowed: dict | None = None) -> list[dict]:
    """Every data-quality issue with why / impact / actions.

    Order: unexpected values first (most likely errors), then duplicates,
    outliers, and missing values. Each issue gets a number ("id") 1, 2, 3 ...
    """
    types = resolve_types(df, variable_types)
    quality = assess_data_quality(df, variable_types, ranges, allowed)
    issues = []

    for problem in quality["unexpected_values"]:
        issues.append(_unexpected_issue(df, problem, types, allowed or {}))
    if quality["duplicates"]["count"] > 0:
        issues.append(_duplicate_issue(df, quality["duplicates"], types))
    for col, info in quality["outliers"].items():
        if info["count"] > 0:
            issues.append(_outlier_issue(df, col, info))
    for col, info in quality["missing_values"].items():
        if info["count"] > 0:
            issues.append(_missing_issue(df, col, info, types))

    for number, issue in enumerate(issues, start=1):
        issue["id"] = number
        issue["changes"] = _possible_changes(issue)
    return issues


def _possible_changes(issue: dict) -> dict:
    """Step 6: which actions can be APPLIED to the analysis copy, and how.

    Returns {action text: change}. "Check the source" and "Keep it" are not in
    here: they are things a human does, not changes to the data.
    """
    rows, col, title = issue["row_numbers"], issue["column"], issue["title"]
    changes = {}
    for text in issue["actions"]:
        if text == ACTIONS["set_missing"]:
            changes[text] = make_change("set_missing", rows, col, issue=title)
        elif text in (ACTIONS["exclude_row"], ACTIONS["exclude_duplicates"]):
            changes[text] = make_change("exclude_rows", rows, issue=title)
        elif text.startswith("Replace '"):
            changes[text] = make_change("replace_value", rows, col,
                                        new_value=issue["replace_with"], issue=title)
    return changes
