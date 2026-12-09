"""Part B Step 1: the per-patient baseline characteristics table ("Table 1").

Almost every clinical or RWE paper starts with "Table 1": who are the patients?
It has one column per group (for example Diabetes: Yes / No) plus an Overall
column, and one block of rows per variable:

    Characteristic          Overall (N=60)   Diabetes: No (N=35)   Diabetes: Yes (N=25)
    Age (years)
        Mean (SD)           62.1 (11.4)      60.3 (10.9)            64.6 (11.8)
        Median [Q1, Q3]     63.0 [53.0, 71.0] ...
    Sex, n (%)
        Female              29 (48.3%)       ...
        Male                31 (51.7%)       ...

Two things make it "per patient" (Part A Step 4 showed why this matters):
  - If a patient has several rows (repeat visits), Table 1 must count them ONCE.
    We keep ONE row per patient: their FIRST visit (earliest date), the usual
    "baseline" in RWE. If there is no date column, their first row in the file.
  - The column headers say N = number of PATIENTS, not rows.

Like every file in tools/: plain Python, no Streamlit, no AI. The data is not changed:
the one-row-per-patient table is a new copy.
"""

from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

from tools.date_checks import read_dates
from tools.variable_types import GROUP_TYPES, NUMBER_TYPES, columns_of_type, resolve_types

MAX_GROUPS = 8          # a group column with more values than this is not offered


class BaselineError(ValueError):
    """The table cannot be made as asked. The message is shown to the user."""


# ---------------------------------------------------------------------------
# 1. One row per patient
# ---------------------------------------------------------------------------

def one_row_per_patient(df: pd.DataFrame, variable_types: dict | None = None
                        ) -> tuple[pd.DataFrame, str]:
    """Keep each patient's baseline row. Returns (table, a sentence saying what we did)."""
    types = resolve_types(df, variable_types)
    ids = columns_of_type(types, "id")
    if not ids:
        return df, (f"No ID column, so each of the {len(df)} rows is counted as one "
                    "patient.")
    patient = ids[0]
    no_id = int(df[patient].isna().sum())
    if not df[patient].dropna().duplicated().any():
        return df, f"One row per patient ({patient}), so every row is used."
    # Rows with an EMPTY patient ID cannot be linked to a patient. We do not guess:
    # they are left out of Table 1, and the note says how many (never silent).
    df = df[df[patient].notna()]

    dates = columns_of_type(types, "date")
    if dates:
        # Sort by the first date column (read the Step 2 way). kind="stable" keeps the
        # file order for ties, so the result is the same every time.
        order = read_dates(df[dates[0]])[0].sort_values(kind="stable", na_position="last")
        chosen = df.loc[order.index].drop_duplicates(patient, keep="first")
        rule = f"their first {dates[0]}"
    else:
        chosen = df.drop_duplicates(patient, keep="first")
        rule = "their first row in the file (no date column)"
    chosen = chosen.sort_index()                     # back to the file order
    note = (f"{len(df) + no_id} rows for {len(chosen)} patients: each patient is counted "
            f"once, using {rule}.")
    if no_id:
        note += (f" {no_id} row(s) with an empty {patient} were left out, because they "
                 "cannot be linked to a patient.")
    return chosen, note


# ---------------------------------------------------------------------------
# 2. The table
# ---------------------------------------------------------------------------

def group_columns(df: pd.DataFrame, variable_types: dict | None = None) -> list[str]:
    """Columns that can split Table 1: categories / yes-no with 2 to MAX_GROUPS values."""
    types = resolve_types(df, variable_types)
    return [c for c in columns_of_type(types, *GROUP_TYPES)
            if 2 <= df[c].nunique() <= MAX_GROUPS]


def _label(col: str, dictionary: dict | None) -> str:
    """'age' -> 'Age (years)' when the data dictionary gives a label and unit."""
    entry = (dictionary or {}).get(col) or {}
    label = entry.get("label") or col
    return f"{label} ({entry['unit']})" if entry.get("unit") else label


def _num(x: float) -> str:
    """1 decimal, rounding a 5 UP (56.25 -> 56.3), the way people round by hand.
    (Python's own f"{x:.1f}" gives 56.2 here, which surprises readers checking by hand.)"""
    return str(Decimal(repr(float(x))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _number_cells(values: pd.Series) -> dict:
    v = values.dropna()
    if v.empty:
        return {"Mean (SD)": "-", "Median [Q1, Q3]": "-"}
    sd = _num(v.std()) if len(v) > 1 else "-"            # SD needs 2 or more values
    return {"Mean (SD)": f"{_num(v.mean())} ({sd})",
            "Median [Q1, Q3]": f"{_num(v.median())} [{_num(v.quantile(0.25))}, "
                               f"{_num(v.quantile(0.75))}]"}


def _count_cell(n: int, total: int) -> str:
    return f"{n} ({_num(100 * n / total)}%)" if total else "0 (-)"


def make_baseline_table(df: pd.DataFrame, variable_types: dict | None = None,
                        group_by: str | None = None, dictionary: dict | None = None,
                        per_patient: bool = True) -> dict:
    """Build Table 1. Returns a plain dict (easy to show, test, export, give to the AI):

      {"columns": ["Characteristic", "Overall (N=60)", "Diabetes: No (N=35)", ...],
       "rows": [{"Characteristic": "Age (years)", "Overall (N=60)": "", ...},     # a heading
                {"Characteristic": "    Mean (SD)", "Overall (N=60)": "62.1 (11.4)", ...}],
       "n_patients": 60, "baseline_rule": "...", "notes": [...]}

    Percentages use the patients WITH a value in that column (missing left out);
    the number missing is shown on its own row, so nothing is hidden.
    """
    types = resolve_types(df, variable_types)
    if group_by is not None and group_by not in group_columns(df, variable_types):
        raise BaselineError(f"'{group_by}' cannot split the table. Choose a category or "
                            f"yes/no column with 2 to {MAX_GROUPS} values.")

    data, rule = one_row_per_patient(df, variable_types) if per_patient \
        else (df, "Every row is counted (not per patient).")
    notes = [rule]

    # The groups: Overall first, then one column per value of group_by
    groups = [("Overall", data)]
    if group_by:
        values = sorted(data[group_by].dropna().unique(), key=str)
        groups += [(f"{group_by}: {v}", data[data[group_by] == v]) for v in values]
        n_no_group = int(data[group_by].isna().sum())
        if n_no_group:
            notes.append(f"{n_no_group} patient(s) with no {group_by} value are only in "
                         "the Overall column.")
    headers = [f"{name} (N={len(part)})" for name, part in groups]

    rows = []

    def add(label: str, cells: list) -> None:
        rows.append({"Characteristic": label, **dict(zip(headers, cells))})

    for col in [c for c in data.columns if types[c] in NUMBER_TYPES]:
        add(_label(col, dictionary), [""] * len(groups))
        per_group = [_number_cells(part[col]) for _, part in groups]
        for stat in ("Mean (SD)", "Median [Q1, Q3]"):
            add(f"    {stat}", [g[stat] for g in per_group])
        _add_missing(add, col, groups)

    for col in [c for c in data.columns if types[c] in GROUP_TYPES and c != group_by]:
        add(f"{_label(col, dictionary)}, n (%)", [""] * len(groups))
        for level in sorted(data[col].dropna().unique(), key=str):
            add(f"    {level}", [_count_cell(int((part[col] == level).sum()),
                                             int(part[col].notna().sum()))
                                 for _, part in groups])
        _add_missing(add, col, groups)

    notes.append("Numbers: mean (SD) and median [Q1, Q3]. Categories: n (%) of patients "
                 "with a value. Missing values are shown on their own row.")
    return {"columns": ["Characteristic"] + headers, "rows": rows,
            "n_patients": int(len(data)), "n_rows_in_file": int(len(df)),
            "group_by": group_by, "baseline_rule": rule, "notes": notes}


def _add_missing(add, col: str, groups: list) -> None:
    """A 'Missing' row, only when at least one group has a missing value."""
    missing = [int(part[col].isna().sum()) for _, part in groups]
    if any(missing):
        add("    Missing, n (%)", [_count_cell(m, len(part))
                                    for m, (_, part) in zip(missing, groups)])


def baseline_as_dataframe(table: dict) -> pd.DataFrame:
    """The table as a DataFrame, columns in order (for the page and for downloads)."""
    return pd.DataFrame(table["rows"], columns=table["columns"])
