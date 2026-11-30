"""Tool 3: Descriptive Statistics.

Answers "What do the patients look like?"
- numbers (age, eGFR ...): mean, SD, median, quartiles, min, max
- categories (sex, diabetes ...): count and % for each value
- a "baseline characteristics" table, like Table 1 in a study paper

Empty cells are left out of the calculation, and we report how many were left out.
"""

import pandas as pd

# V2: which columns are numbers and which are categories is decided in ONE
# place: the user's confirmed types, or Python's guesses if not confirmed.
# (V1 had its own "is this an ID?" rule here. It moved to variable_types.py.)
from tools.variable_types import GROUP_TYPES, NUMBER_TYPES, columns_of_type, resolve_types


def summarize_numeric(df: pd.DataFrame, columns: list | None = None,
                      variable_types: dict | None = None) -> dict:
    if columns is None:
        columns = columns_of_type(resolve_types(df, variable_types), *NUMBER_TYPES)
    result = {}
    for col in columns:
        values = df[col].dropna()                  # leave out empty cells
        if values.empty:
            result[col] = {"n": 0, "missing": int(df[col].isna().sum())}
            continue
        result[col] = {
            "n": int(values.count()),              # how many values were used
            "missing": int(df[col].isna().sum()),
            "mean": round(float(values.mean()), 2),
            "sd": round(float(values.std()), 2),   # standard deviation (spread)
            "median": round(float(values.median()), 2),
            "q1": round(float(values.quantile(0.25)), 2),
            "q3": round(float(values.quantile(0.75)), 2),
            "min": round(float(values.min()), 2),
            "max": round(float(values.max()), 2),
        }
    return result


def summarize_categorical(df: pd.DataFrame, columns: list | None = None,
                          variable_types: dict | None = None) -> dict:
    if columns is None:
        columns = columns_of_type(resolve_types(df, variable_types), *GROUP_TYPES)
    result = {}
    for col in columns:
        counts = df[col].value_counts(dropna=True).sort_index()   # count of each value, A-Z
        n = int(counts.sum())
        result[col] = {
            "n": n,
            "missing": int(df[col].isna().sum()),
            "levels": {str(level): {"count": int(c), "percent": round(100 * c / n, 1)}
                       for level, c in counts.items()},
        }
    return result


def baseline_characteristics(df: pd.DataFrame, variable_types: dict | None = None) -> list:
    """One easy-to-read row per variable, like 'Table 1' in a clinical paper.

    Numbers -> "mean (SD)" and "median [Q1, Q3]"
    Categories -> "count (%)" for each value
    """
    rows = []
    for col, s in summarize_numeric(df, variable_types=variable_types).items():
        if s["n"] == 0:
            continue
        rows.append({"variable": col, "level": "mean (SD)",
                     "value": f"{s['mean']} ({s['sd']})", "n": s["n"]})
        rows.append({"variable": col, "level": "median [Q1, Q3]",
                     "value": f"{s['median']} [{s['q1']}, {s['q3']}]", "n": s["n"]})
    for col, s in summarize_categorical(df, variable_types=variable_types).items():
        for level, info in s["levels"].items():
            rows.append({"variable": col, "level": level,
                         "value": f"{info['count']} ({info['percent']}%)", "n": s["n"]})
    return rows


def describe_dataset(df: pd.DataFrame, variable_types: dict | None = None) -> dict:
    """Run everything above and return one dict (this is what the AI will call later)."""
    return {
        "numeric_summary": summarize_numeric(df, variable_types=variable_types),
        "categorical_summary": summarize_categorical(df, variable_types=variable_types),
        "baseline_table": baseline_characteristics(df, variable_types),
        "note": "Missing values were left out of each calculation. Results are descriptive only.",
    }
