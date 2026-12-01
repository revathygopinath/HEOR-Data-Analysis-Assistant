"""The data dictionary: the user's own rules for each column (optional).

A data dictionary is a small table that travels WITH the dataset.
It is written by the person who knows the study, not by the programmer.
One row per column:

    column      label            unit    allowed_values   min   max
    age         Age              years                    0     120
    sex         Sex                      Male; Female
    eGFR        eGFR             mL/min                   0     200

- allowed_values: the values a category column may have, separated by ";"
- min / max:      the plausible range of a number column

Why? So the quality checks use the USER's rules for THIS study, instead of
rules written in the code for one disease. New disease = new small file,
not new code.

This file has NO Streamlit and NO AI. It only reads, checks and converts.
It never changes the patient data.
"""

import io

import pandas as pd

from tools.variable_types import GROUP_TYPES, resolve_types

# The columns a dictionary file has, in this order.
DICTIONARY_COLUMNS = ["column", "label", "unit", "allowed_values", "min", "max"]
SEPARATOR = ";"                  # between allowed values: "Male; Female"


class DictionaryError(Exception):
    """The dictionary file cannot be used at all. The message is shown to the user."""


# ---------------------------------------------------------------------------
# 1. A template to help the user start
# ---------------------------------------------------------------------------

def make_template(df: pd.DataFrame, variable_types: dict | None = None) -> pd.DataFrame:
    """A dictionary with one row per column, ready to fill in.

    - column names: filled in for you
    - allowed values: for category / binary columns, the values SEEN in the data,
      so the user only has to DELETE the ones that should not be there
    - min / max: left EMPTY on purpose. We cannot guess a plausible range from
      the data itself: then every value, even age 150, would look "fine".
      Ranges must come from human knowledge (the study protocol).
    """
    types = resolve_types(df, variable_types)
    rows = []
    for col in df.columns:
        allowed = ""
        if types[col] in GROUP_TYPES:
            seen = sorted(df[col].dropna().unique(), key=str)
            allowed = f"{SEPARATOR} ".join(_as_text(v) for v in seen)
        rows.append({"column": col, "label": "", "unit": "", "allowed_values": allowed,
                     "min": None, "max": None})
    return pd.DataFrame(rows, columns=DICTIONARY_COLUMNS)


def _as_text(value) -> str:
    """1.0 -> "1", so a 0/1 column shows "0; 1" and not "0.0; 1.0"."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


# ---------------------------------------------------------------------------
# 2. Read a dictionary file (CSV or the first sheet of an Excel file)
# ---------------------------------------------------------------------------

def read_dictionary_file(file_name: str, file_bytes: bytes) -> pd.DataFrame:
    """Read the uploaded file into a table. All cells are read as text first."""
    try:
        if file_name.lower().endswith(".csv"):
            table = pd.read_csv(io.BytesIO(file_bytes), dtype=str)
        elif file_name.lower().endswith(".xlsx"):
            table = pd.read_excel(io.BytesIO(file_bytes), dtype=str, engine="openpyxl")
        else:
            raise DictionaryError("Please upload the dictionary as a .csv or .xlsx file.")
    except DictionaryError:
        raise
    except Exception as err:
        raise DictionaryError(f"The dictionary file could not be read: {err}")

    # Be kind about header spelling: " Allowed Values " -> "allowed_values"
    table.columns = [str(c).strip().lower().replace(" ", "_") for c in table.columns]
    if "column" not in table.columns:
        raise DictionaryError(
            "The dictionary needs a 'column' header. Expected headers: "
            + ", ".join(DICTIONARY_COLUMNS))
    for name in DICTIONARY_COLUMNS:          # missing optional headers -> empty
        if name not in table.columns:
            table[name] = None
    return table[DICTIONARY_COLUMNS]


# ---------------------------------------------------------------------------
# 3. Check the dictionary against the data, and turn it into clean rules
# ---------------------------------------------------------------------------

def _blank(value) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value)) \
        or str(value).strip() == ""


def check_dictionary(table: pd.DataFrame, df: pd.DataFrame) -> tuple[dict, list]:
    """Check every row. Returns (dictionary, problems).

    dictionary = {column: {"label", "unit", "allowed", "min", "max"}}
                 only the rows that are OK
    problems   = [("error" or "warning", message), ...]
                 error   = this row cannot be used (it is left out)
                 warning = the row is used, but please look at it
    """
    dictionary, problems = {}, []

    for _, row in table.iterrows():
        col = "" if _blank(row["column"]) else str(row["column"]).strip()
        if not col:
            continue                                         # empty line in the file
        if col not in df.columns:
            problems.append(("warning", f"'{col}' is in the dictionary but not in the "
                                        "data. This row is ignored."))
            continue
        if col in dictionary:
            problems.append(("error", f"'{col}' is in the dictionary twice. "
                                      "Only the first row is used."))
            continue

        entry = {"label": None if _blank(row["label"]) else str(row["label"]).strip(),
                 "unit": None if _blank(row["unit"]) else str(row["unit"]).strip(),
                 "allowed": None, "min": None, "max": None}
        is_number = pd.api.types.is_numeric_dtype(df[col])

        # --- min / max ---
        bad_row = False
        for side in ("min", "max"):
            if _blank(row[side]):
                continue
            number = pd.to_numeric(str(row[side]).strip(), errors="coerce")
            if pd.isna(number):
                problems.append(("error", f"'{col}': {side} = '{row[side]}' is not a number."))
                bad_row = True
            else:
                entry[side] = float(number)
        if (entry["min"] is not None or entry["max"] is not None) and not is_number:
            problems.append(("error", f"'{col}' holds text, so it cannot have a min/max "
                                      "range. Use allowed values instead."))
            bad_row = True
        if entry["min"] is not None and entry["max"] is not None \
                and entry["min"] > entry["max"]:
            problems.append(("error", f"'{col}': min ({entry['min']:g}) is bigger than "
                                      f"max ({entry['max']:g})."))
            bad_row = True

        # --- allowed values ---
        if not _blank(row["allowed_values"]):
            values = [v.strip() for v in str(row["allowed_values"]).split(SEPARATOR)
                      if v.strip()]
            if is_number:
                # The data holds numbers (e.g. 0/1), so the allowed values must be numbers too
                numbers = pd.to_numeric(pd.Series(values), errors="coerce")
                if numbers.isna().any():
                    problems.append(("error", f"'{col}' holds numbers, but some allowed "
                                              f"values are text: {values}."))
                    bad_row = True
                else:
                    values = numbers.tolist()
            entry["allowed"] = values

        if bad_row:
            continue                       # leave the whole row out; the user fixes it
        dictionary[col] = entry

    return dictionary, problems


def dictionary_to_rules(dictionary: dict | None) -> tuple[dict | None, dict | None]:
    """Turn the dictionary into the two simple inputs the quality tool understands:

        ranges  = {column: (min, max)}         (a missing side = no limit)
        allowed = {column: [allowed values]}

    No dictionary -> (None, None): the quality tool then skips this check.
    """
    if not dictionary:
        return None, None
    ranges, allowed = {}, {}
    for col, entry in dictionary.items():
        if entry["min"] is not None or entry["max"] is not None:
            low = entry["min"] if entry["min"] is not None else float("-inf")
            high = entry["max"] if entry["max"] is not None else float("inf")
            ranges[col] = (low, high)
        if entry["allowed"]:
            allowed[col] = entry["allowed"]
    return ranges, allowed


def dictionary_as_table(dictionary: dict) -> pd.DataFrame:
    """The saved dictionary as a table again (to show it, or put it in the report)."""
    rows = []
    for col, e in dictionary.items():
        rows.append({
            "column": col, "label": e["label"] or "", "unit": e["unit"] or "",
            "allowed_values": f"{SEPARATOR} ".join(_as_text(v) for v in e["allowed"] or []),
            "min": e["min"], "max": e["max"],
        })
    return pd.DataFrame(rows, columns=DICTIONARY_COLUMNS)
