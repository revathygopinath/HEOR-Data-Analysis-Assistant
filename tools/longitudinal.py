"""Repeat visits vs true duplicates (Part A feedback, Step 4).

Many HEOR / RWE files are LONGITUDINAL: one patient has several rows
(several hospital stays, visits or prescriptions). That is normal.
But the old duplicate check only asked "is this row an exact copy?".
It could not tell these three cases apart:

  Same patient, DIFFERENT date            -> a REPEAT VISIT. Normal. Keep it.
  Same patient, SAME date, same values    -> a TRUE DUPLICATE. Probably entered twice.
  Same patient, SAME date, OTHER values   -> a CONFLICT. Two different records of one
                                             visit (e.g. eGFR 38.1 and 44.0). Which is right?

How we know "same patient" and "same date":
  - patient column = the first column of type "id"   (Variable Setup page)
  - visit column   = the first column of type "date" (Variable Setup page)
  No ID column -> we cannot tell patients apart, so we only report exact copies.
  No date column -> repeated IDs are reported, but we cannot say if they are visits.

Like every file in tools/: plain Python, no Streamlit, no AI. It never changes the data.
"""

import pandas as pd

from tools.date_checks import read_dates
from tools.variable_types import columns_of_type, resolve_types

MAX_GROUPS = 20          # how many example groups we keep for the page and the AI


def _row_numbers(index) -> list[int]:
    return [int(i) + 1 for i in index]


def check_repeated_records(df: pd.DataFrame, variable_types: dict | None = None) -> dict:
    """Describe the patient structure and sort repeated rows into the three cases.

    Returns, for example:
      {"patient_column": "patient_id", "visit_column": "admission_date",
       "n_rows": 91, "n_patients": 60, "n_patients_with_repeats": 22,
       "rows_per_patient": {"min": 1, "median": 1.0, "max": 3},
       "is_longitudinal": True,
       "repeat_visit_rows": 29,                 # extra rows that are real repeat visits
       "true_duplicates": {"rows": [90], "groups": [...]},
       "conflicts": {"rows": [5, 91], "groups": [{"patient": "CKD-004", "date": "2021-03-02",
                                                  "rows": [5, 91], "columns_that_differ": ["egfr"]}]},
       "note": "..."}
    """
    types = resolve_types(df, variable_types)
    ids = columns_of_type(types, "id")
    dates = columns_of_type(types, "date")
    patient_col = ids[0] if ids else None
    visit_col = dates[0] if dates else None

    result = {"patient_column": patient_col, "visit_column": visit_col, "n_rows": int(len(df)),
              "n_patients": None, "n_patients_with_repeats": 0, "rows_per_patient": None,
              "is_longitudinal": False, "repeat_visit_rows": 0,
              "true_duplicates": {"rows": [], "groups": []},
              "conflicts": {"rows": [], "groups": []}, "note": ""}

    if patient_col is None:
        result["note"] = ("No ID column, so patients cannot be told apart. Only exact copies "
                          "of rows are checked (see Duplicate rows).")
        return result

    ids_known = df[df[patient_col].notna()]
    per_patient = ids_known.groupby(patient_col).size()
    result.update({
        "n_patients": int(len(per_patient)),
        "n_patients_with_repeats": int((per_patient > 1).sum()),
        "rows_per_patient": {"min": int(per_patient.min()), "median": float(per_patient.median()),
                             "max": int(per_patient.max())} if len(per_patient) else None,
        "is_longitudinal": bool((per_patient > 1).any()),
    })
    if not result["is_longitudinal"]:
        result["note"] = "One row per patient. No repeated patients."
        return result

    if visit_col is None:
        result["note"] = (f"{result['n_patients_with_repeats']} patients have more than one "
                          "row, but there is no date column, so we cannot tell repeat visits "
                          "from duplicates. Set the visit date column's type to 'date' on "
                          "the Variable Setup page.")
        return result

    # The visit "key": patient + visit date (dates read the Step 2 way, so
    # 2021-03-05 and 05/03/2021 count as the SAME day)
    visit_day = read_dates(ids_known[visit_col])[0]
    key = pd.DataFrame({"patient": ids_known[patient_col], "day": visit_day})
    key = key[key["day"].notna()]                         # unreadable dates: not judged
    other_cols = [c for c in df.columns if c not in (patient_col, visit_col)]

    dup_groups, conflict_groups = [], []
    for (patient, day), group in key.groupby(["patient", "day"]):
        if len(group) < 2:
            continue
        rows = df.loc[group.index]
        # Which other columns have more than one value inside this group?
        # (two empty cells count as the same; dropna=False keeps "empty" as a value)
        differ = [c for c in other_cols if rows[c].astype(str).nunique(dropna=False) > 1]
        info = {"patient": str(patient), "date": day.strftime("%Y-%m-%d"),
                "rows": _row_numbers(group.index), "columns_that_differ": differ}
        (conflict_groups if differ else dup_groups).append(info)

    extra_dup_rows = [r for g in dup_groups for r in g["rows"][1:]]       # keep the first
    conflict_rows = [r for g in conflict_groups for r in g["rows"]]
    same_day_extra = sum(len(g["rows"]) - 1 for g in dup_groups + conflict_groups)
    result.update({
        # rows beyond the first per patient, minus those explained by same-day repeats
        "repeat_visit_rows": int(len(ids_known) - len(per_patient) - same_day_extra),
        "true_duplicates": {"rows": sorted(extra_dup_rows), "groups": dup_groups[:MAX_GROUPS]},
        "conflicts": {"rows": sorted(conflict_rows), "groups": conflict_groups[:MAX_GROUPS]},
        "note": (f"{result['n_patients_with_repeats']} of {result['n_patients']} patients have "
                 f"more than one row. A row is a repeat visit if the same {patient_col} has a "
                 f"different {visit_col}. Same {patient_col} + same {visit_col} is a "
                 "duplicate (all values equal) or a conflict (some values differ)."),
    })
    return result


def repeated_records_summary(rep: dict) -> list[str]:
    """Short plain-English lines for the data-quality summary."""
    if not rep["is_longitudinal"]:
        return []
    lines = [f"{rep['n_rows']} rows for {rep['n_patients']} patients: "
             f"{rep['n_patients_with_repeats']} patients have more than one row."]
    if rep["visit_column"]:
        n_dup, n_conf = len(rep["true_duplicates"]["rows"]), len(rep["conflicts"]["groups"])
        lines.append(f"{rep['repeat_visit_rows']} rows are repeat visits (normal); "
                     f"{n_dup} {'row is a' if n_dup == 1 else 'rows are'} same-day duplicate"
                     f"{'' if n_dup == 1 else 's'}; {n_conf} same-day "
                     f"{'visit has' if n_conf == 1 else 'visits have'} conflicting values.")
    return lines
