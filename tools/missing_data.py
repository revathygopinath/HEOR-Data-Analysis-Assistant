"""Part B Step 2: the missing-data section that goes with Table 1.

A reviewer reading Table 1 always asks: "How much data was missing, and what did
you do about it?" This tool answers both, for the SAME patients as Table 1
(one row per patient, see tools/baseline_table.py):

  1. Missing per variable: n (%) of patients with no value, overall and per group.
     Example: egfr  Overall 3 (5.0%)   sex: Female 1 (3.1%)   sex: Male 2 (7.1%)
  2. Complete data: how many patients have a value in EVERY analysed variable.
  3. Simple flags (rules written below, not guessed by an AI):
       - a lot missing in one variable (20% or more)
       - missing much more often in one group than another (10 percentage points or more,
         only for groups with 10 or more patients), because then a group comparison
         could be unfair.
  4. A written statement of how missing data were handled: SHREE never fills in
     (imputes) values. Each number uses the patients who HAVE a value
     ("available-case analysis"), so n can differ from one variable to the next.

Like every file in tools/: plain Python, no Streamlit, no AI. The data is not changed.
"""

import pandas as pd

from tools.baseline_table import (BaselineError, _count_cell, _label, _num, group_columns,
                                  one_row_per_patient)
from tools.variable_types import GROUP_TYPES, NUMBER_TYPES, columns_of_type, resolve_types

# The flag rules. Written here once, shown to the user, used in the tests.
HIGH_MISSING_PERCENT = 20.0      # 20% or more missing in one variable -> flag
GROUP_GAP_POINTS = 10.0          # missing % differs by 10 points or more between groups -> flag
MIN_GROUP_SIZE = 10              # groups smaller than this are left out of the gap flag:
                                 # with 3 patients, ONE missing value is already 33%

HANDLING_STATEMENT = (
    "Missing values were not filled in (no imputation). Each statistic uses the patients "
    "who have a value for that variable (available-case analysis), so the number of "
    "patients (n) can differ from one variable to the next. Patients with missing values "
    "were not removed from the dataset.")


def _pct(n: int, total: int) -> float:
    return float(_num(100 * n / total)) if total else 0.0


def missing_data_summary(df: pd.DataFrame, variable_types: dict | None = None,
                         group_by: str | None = None, dictionary: dict | None = None,
                         per_patient: bool = True) -> dict:
    """Missing data for the Table 1 patients. Returns a plain dict:

      {"columns": ["Variable", "Overall (N=60)", "sex: Female (N=32)", ...],
       "rows": [{"Variable": "egfr", "Overall (N=60)": "3 (5.0%)", ...}, ...],
       "variables": [{"variable": "egfr", "missing": 3, "percent": 5.0,
                      "by_group": {"Female": {"missing": 1, "percent": 3.1}, ...}}],
       "complete": {"n": 55, "percent": 91.7, "by_group": {...}},
       "flags": ["..."], "handling_statement": "...", "notes": ["..."]}
    """
    types = resolve_types(df, variable_types)
    if group_by is not None and group_by not in group_columns(df, variable_types):
        raise BaselineError(f"'{group_by}' cannot split the table. Choose a category or "
                            "yes/no column with a few values.")

    data, rule = one_row_per_patient(df, variable_types) if per_patient \
        else (df, "Every row is counted (not per patient).")
    # The variables Table 1 shows: numbers and categories (IDs and dates are not analysed)
    variables = [c for c in columns_of_type(types, *NUMBER_TYPES, *GROUP_TYPES)
                 if c != group_by]

    groups = [("Overall", None, data)]
    if group_by:
        for value in sorted(data[group_by].dropna().unique(), key=str):
            groups.append((f"{group_by}: {value}", str(value), data[data[group_by] == value]))
    headers = [f"{name} (N={len(part)})" for name, _, part in groups]
    group_sizes = {key: len(part) for _, key, part in groups if key is not None}

    rows, details, flags = [], [], []
    for col in variables:
        per_group = {}
        cells = []
        for (_, key, part) in groups:
            n_missing = int(part[col].isna().sum())
            cells.append(_count_cell(n_missing, len(part)))
            if key is not None:
                per_group[key] = {"missing": n_missing,
                                  "percent": _pct(n_missing, len(part))}
        n_missing = int(data[col].isna().sum())
        percent = _pct(n_missing, len(data))
        rows.append({"Variable": _label(col, dictionary), **dict(zip(headers, cells))})
        details.append({"variable": col, "missing": n_missing, "percent": percent,
                        "by_group": per_group})

        if n_missing and percent >= HIGH_MISSING_PERCENT:
            flags.append(f"{col}: {n_missing} of {len(data)} patients ({percent}%) have no "
                         f"value ({HIGH_MISSING_PERCENT:g}% or more). Results for {col} rest "
                         "on fewer patients and may not represent everyone.")
        big_enough = {k: v for k, v in per_group.items() if group_sizes[k] >= MIN_GROUP_SIZE}
        if len(big_enough) >= 2:
            low = min(big_enough.items(), key=lambda kv: kv[1]["percent"])
            high = max(big_enough.items(), key=lambda kv: kv[1]["percent"])
            gap = float(_num(high[1]["percent"] - low[1]["percent"]))
            if gap >= GROUP_GAP_POINTS:
                flags.append(f"{col} is missing more often for {group_by} = {high[0]} "
                             f"({high[1]['percent']}%) than for {group_by} = {low[0]} "
                             f"({low[1]['percent']}%), a gap of {gap} percentage points "
                             f"({GROUP_GAP_POINTS:g} or more). A comparison of {col} between "
                             "these groups could be unfair. Please review.")

    # Patients with a value in EVERY analysed variable ("complete cases")
    complete_cells, complete_by_group = [], {}
    for (_, key, part) in groups:
        n_complete = int(part[variables].notna().all(axis=1).sum()) if variables \
            else len(part)
        complete_cells.append(_count_cell(n_complete, len(part)))
        if key is not None:
            complete_by_group[key] = {"n": n_complete, "percent": _pct(n_complete, len(part))}
    n_complete = int(data[variables].notna().all(axis=1).sum()) if variables else len(data)
    rows.append({"Variable": f"Complete data (all {len(variables)} variables)",
                 **dict(zip(headers, complete_cells))})

    notes = [rule,
             "Cells show the number (%) of patients with NO value. The last row shows the "
             "patients who have a value in every variable."]
    if group_by:
        n_no_group = int(data[group_by].isna().sum())
        if n_no_group:
            notes.append(f"{n_no_group} patient(s) with no {group_by} value are only in "
                         "the Overall column.")
    if not any(d["missing"] for d in details):
        notes.append("No missing values in the analysed variables.")

    return {"columns": ["Variable"] + headers, "rows": rows, "variables": details,
            "complete": {"n": n_complete, "percent": _pct(n_complete, len(data)),
                         "by_group": complete_by_group},
            "n_patients": int(len(data)), "group_by": group_by, "flags": flags,
            "handling_statement": HANDLING_STATEMENT, "notes": notes}


def missing_as_dataframe(summary: dict) -> pd.DataFrame:
    """The table as a DataFrame, columns in order (for the page and for downloads)."""
    return pd.DataFrame(summary["rows"], columns=summary["columns"])
