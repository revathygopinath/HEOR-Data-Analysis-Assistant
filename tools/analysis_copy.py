"""The analysis copy: original data + a list of approved changes.

The big idea (simple, and safe):

    original data   (NEVER changed, kept exactly as uploaded)
        +
    list of changes (each one approved by the analyst, in order)
        =
    analysis copy   (what the pages, the AI and the report analyse)

We do not save the changed table itself. We save only the LIST of changes,
and rebuild the copy from the original whenever we need it. So:
  - "Reset"     = empty the list           -> the copy is the original again
  - "Undo last" = remove the last change   -> rebuilt without it
  - the report can list exactly what was changed (reproducible)

A change is a small dict, for example:
    {"action": "set_missing", "rows": [4], "column": "bmi",
     "new_value": None, "issue": "bmi: unexpected value 250 (row 4)"}

Row numbers are the SAME as on the Data Quality page (first patient = row 1).
Excluded rows keep their row numbers, so "row 4" always means the same patient.

Like every file in tools/: no Streamlit, no AI, and the original is never changed.
"""

import pandas as pd

ACTION_TYPES = ("exclude_rows", "set_missing", "replace_value")


class ChangeError(Exception):
    """A change that cannot be applied. The message is shown to the user."""


def make_change(action: str, rows: list, column: str | None = None,
                new_value=None, issue: str = "") -> dict:
    """Build one change (a plain dict, easy to save and to print in a report)."""
    return {"action": action, "rows": [int(r) for r in rows], "column": column,
            "new_value": new_value, "issue": issue}


def check_change(original: pd.DataFrame, change: dict) -> None:
    """Raise ChangeError if the change does not fit the data."""
    if change["action"] not in ACTION_TYPES:
        raise ChangeError(f"Unknown action '{change['action']}'. Use one of {ACTION_TYPES}.")
    if not change["rows"]:
        raise ChangeError("The change has no rows.")
    missing_rows = [r for r in change["rows"] if (r - 1) not in original.index]
    if missing_rows:
        raise ChangeError(f"Row(s) {missing_rows} do not exist. Rows go from 1 to {len(original)}.")
    if change["action"] != "exclude_rows" and change["column"] not in original.columns:
        raise ChangeError(f"Column '{change['column']}' not found.")


def apply_changes(original: pd.DataFrame, changes: list[dict]) -> pd.DataFrame:
    """Build the analysis copy: apply every change, in order, to a COPY of the original."""
    df = original.copy(deep=True)               # deep copy: the original is never touched
    for change in changes:
        check_change(original, change)
        index = [r - 1 for r in change["rows"] if (r - 1) in df.index]   # row 1 = index 0
        if change["action"] == "exclude_rows":
            df = df.drop(index=index)            # other rows keep their row numbers
        elif change["action"] == "set_missing":
            df.loc[index, change["column"]] = None
        elif change["action"] == "replace_value":
            df.loc[index, change["column"]] = change["new_value"]
    return df


def describe_change(change: dict) -> str:
    """One plain-English line, for the page and the report."""
    rows = ", ".join(str(r) for r in change["rows"])
    word = "row" if len(change["rows"]) == 1 else "rows"
    if change["action"] == "exclude_rows":
        return f"Excluded {word} {rows} from the analysis."
    if change["action"] == "set_missing":
        return f"Set {change['column']} to missing in {word} {rows}."
    return f"Replaced {change['column']} with '{change['new_value']}' in {word} {rows}."


def compare_rows(original: pd.DataFrame, copy: pd.DataFrame, changes: list[dict]) -> pd.DataFrame:
    """Before / after table of the rows that were changed, for checking by eye."""
    rows = sorted({r for c in changes for r in c["rows"]})
    table = []
    for r in rows:
        before = original.loc[r - 1]
        if (r - 1) not in copy.index:
            table.append({"row": r, "column": "(whole row)", "original": "kept",
                          "analysis copy": "excluded"})
            continue
        after = copy.loc[r - 1]
        for col in original.columns:
            if not _same(before[col], after[col]):
                table.append({"row": r, "column": col, "original": _show(before[col]),
                              "analysis copy": _show(after[col])})
    return pd.DataFrame(table, columns=["row", "column", "original", "analysis copy"])


def _show(value) -> str:
    return "(missing)" if pd.isna(value) else str(value)


def _same(a, b) -> bool:
    """Are two cells the same? Two empty cells count as the same."""
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    return a == b
