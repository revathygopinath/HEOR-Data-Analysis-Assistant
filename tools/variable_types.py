"""Variable types: guess the type of each column, and check the user's choice.

Why do we need this?
In V1 the tools guessed types from how pandas stored each column.
That fails in common cases:
- sex coded as 0 / 1 looks like a NUMBER, but it is a yes/no (binary) variable.
- CKD stage coded 1-5 looks like a number, but it is a category.
- a visit date stored as text looks like a category.
So now Python makes a first GUESS, the user CONFIRMS or changes it on the
Variable Setup page, and (in the next step) the tools use the confirmed types.

Same rules as every file in tools/: plain Python in, plain Python out,
never change the data, no Streamlit, no LLM.
"""

import re
import warnings

import pandas as pd

# The five types a user can choose. The order is the order shown in the dropdown.
VARIABLE_TYPES = ["numerical", "categorical", "binary", "date", "id"]

TYPE_MEANINGS = {
    "numerical": "a measured number (age, eGFR, HbA1c). We calculate mean, SD, median.",
    "categorical": "a group or label (sex, stage, region). We count each value.",
    "binary": "only two possible values (Yes/No, 0/1). We count each value.",
    "date": "a calendar date (diagnosis date, visit date).",
    "id": "a patient or record identifier. Not analysed, only used to find duplicates.",
}

# A name that looks like an ID: "id", "patient_id", "Subject ID", "id_no", "PatientID".
# We do NOT use "ends with id", because then "covid" or "paid" would count as IDs.
_ID_NAME = re.compile(r"(^id$)|(^id[_\s])|([_\s]id$)|(patientid$)|(subjectid$)|(recordid$)",
                      re.IGNORECASE)

# Text that might be a date: has a digit and a "-", "/" or "." between parts
_DATE_LIKE = re.compile(r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}")


def _share_parsed_as_dates(values: pd.Series) -> float:
    """Of the non-empty text values, what share can be read as a date (0 to 1)?"""
    text = values.dropna().astype(str).str.strip()
    # Part A feedback Step 2: a FEW bad entries ("not known", "31/02/2021") must not
    # hide a date column, otherwise the date checks would never see it.
    # So 90% date-like is enough (before: 100%).
    if text.empty or text.str.match(_DATE_LIKE).mean() < 0.9:
        return 0.0
    with warnings.catch_warnings():          # pandas warns about mixed formats
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(text, errors="coerce", format="mixed")
    return float(parsed.notna().mean())


def guess_type(series: pd.Series) -> tuple[str, str]:
    """Guess one column's type. Returns (type, reason in plain English).

    The rules are checked in this order. The first rule that fits wins.
    """
    values = series.dropna()
    n_unique = values.nunique()

    if values.empty:
        return "categorical", "The column is empty, so we cannot tell. Please choose."

    if pd.api.types.is_datetime64_any_dtype(series):
        return "date", "The values are stored as dates."

    if _ID_NAME.search(str(series.name).strip()):
        return "id", "The column name looks like an ID."

    is_number = pd.api.types.is_numeric_dtype(series)
    # Two text values (Yes/No) = binary. For numbers we only say binary for 0/1,
    # because two numbers like 50 and 60 in a tiny table are still measurements.
    if n_unique == 2 and (not is_number or set(values.unique()) <= {0, 1}):
        shown = ", ".join(str(v) for v in sorted(values.unique(), key=str))
        return "binary", f"It has exactly 2 different values ({shown})."

    if is_number:
        return "numerical", "The values are numbers."

    if _share_parsed_as_dates(values) >= 0.9:
        return "date", "The text values look like dates."

    if n_unique / len(values) > 0.9 and len(values) >= 10:
        return "id", "Almost every value is different, like an ID."

    return "categorical", f"The values are text with {n_unique} different values."


def guess_types(df: pd.DataFrame) -> dict:
    """Guess every column. Returns {column: {"type": ..., "reason": ...}}."""
    result = {}
    for col in df.columns:
        kind, reason = guess_type(df[col])
        result[col] = {"type": kind, "reason": reason}
    return result


def check_type_choice(series: pd.Series, chosen: str) -> tuple[str, str] | None:
    """Does the chosen type fit the data? Returns None if fine, otherwise
    ("error", message) when the tools could not work with this choice, or
    ("warning", message) when it works but the user should double-check.
    """
    if chosen not in VARIABLE_TYPES:
        return "error", f"'{chosen}' is not a type we know. Choose one of {VARIABLE_TYPES}."

    values = series.dropna()
    n_unique = values.nunique()

    if chosen == "numerical" and not pd.api.types.is_numeric_dtype(series):
        as_numbers = pd.to_numeric(values, errors="coerce")
        bad = values[as_numbers.isna()]
        examples = ", ".join(repr(v) for v in bad.unique()[:3])
        return "error", (f"{len(bad)} value(s) are not numbers (for example {examples}). "
                         "We do not change your data, so this column cannot be numerical "
                         "yet. Fix the file, or choose categorical.")

    if chosen == "binary" and n_unique > 2:
        return "error", f"It has {n_unique} different values, but binary allows only 2."

    if chosen == "date" and not pd.api.types.is_datetime64_any_dtype(series):
        share = _share_parsed_as_dates(values)
        if share < 1.0:
            return "warning", (f"Only {round(100 * share)}% of the values can be read as "
                               "dates. The rest will be treated as missing dates.")

    if chosen == "categorical" and n_unique > 20:
        return "warning", (f"It has {n_unique} different values. That is a lot for a "
                           "category. Is it really a number or an ID?")

    if chosen == "numerical" and n_unique == 2:
        return "warning", "It has only 2 different values. Is it really binary?"

    return None


def check_all_choices(df: pd.DataFrame, chosen_types: dict) -> dict:
    """Check every column. Returns {column: ("error"/"warning", message)} for problems only."""
    problems = {}
    for col in df.columns:
        problem = check_type_choice(df[col], chosen_types.get(col, "missing"))
        if problem:
            problems[col] = problem
    return problems


# ---------------------------------------------------------------------------
# Used by the analysis tools (Step 2b)
# ---------------------------------------------------------------------------

def resolve_types(df: pd.DataFrame, variable_types: dict | None = None) -> dict:
    """The type to USE for every column: {column: type}.

    - If the user confirmed a type for a column, we use the user's type.
    - Otherwise we use Python's guess.
    So every tool works the same way, confirmed or not.
    """
    confirmed = variable_types or {}
    return {col: confirmed.get(col) or guess_type(df[col])[0] for col in df.columns}


def columns_of_type(types: dict, *kinds: str) -> list:
    """Column names with one of the given types, in table order.
    Example: columns_of_type(types, "categorical", "binary")"""
    return [col for col, kind in types.items() if kind in kinds]


# Which types each kind of analysis uses. Written ONCE here, used by every tool.
NUMBER_TYPES = ("numerical",)
GROUP_TYPES = ("categorical", "binary")     # counted: n (%) for each value
