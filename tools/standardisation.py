"""Value standardisation (Part A feedback, Step 1): find values that are written
in different ways but probably mean the same thing.

Example: a "sex" column that contains   Male, male, M, "Male "  (extra space).
A person sees ONE group. A computer sees FOUR different groups, so the
baseline table would show four rows for sex, and every percentage is wrong.

How we decide that two values "probably mean the same" (simple rules, no AI):
  Rule 1. Ignore upper/lower case and extra spaces:   "Male", "male", " MALE " -> same
  Rule 2. A single letter is a short form of a word in the same column,
          if exactly ONE word in that column starts with that letter:
          "M" -> "Male" (only Male starts with M)       "Y" -> "Yes"
          If two words start with the same letter (e.g. "Mild" and "Moderate"),
          we do NOT guess. The letter stays its own group.

Which spelling do we suggest as the standard?
  1. If the user's data dictionary lists the allowed values, the dictionary
     spelling wins (the study's own rule). Example: allowed "F; M" -> "F".
  2. Otherwise: the full word (not the short letter), written the way it is
     written most often in the data.

Like every file in tools/: plain Python, no Streamlit, no AI.
It only FINDS and SUGGESTS. It never changes the data. A human approves
each change on the Data Quality page (and it goes into the decision log).
"""

import re

import pandas as pd

from tools.variable_types import GROUP_TYPES, columns_of_type, resolve_types


def _key(value) -> str:
    """Rule 1: the 'comparison form' of a value: lower case, single spaces.
    "  Male " -> "male",   "Former  smoker" -> "former smoker" """
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def _row_numbers(index) -> list[int]:
    """pandas counts rows from 0; people count from 1 (same as everywhere else)."""
    return [int(i) + 1 for i in index]


def _group_keys(keys: list[str]) -> dict[str, str]:
    """Rule 2: map every key to the key of its group.

    Returns {key: group key}. Example for ["m", "male", "f", "female"]:
        {"m": "male", "male": "male", "f": "female", "female": "female"}
    """
    group_of = {k: k for k in keys}
    words = [k for k in keys if len(k) > 1]
    for k in keys:
        if len(k) == 1:
            matches = [w for w in words if w.startswith(k)]
            if len(matches) == 1:                 # exactly one word: safe to group
                group_of[k] = matches[0]
    return group_of


def _choose_standard(variants: pd.Series, allowed: list | None) -> str:
    """Pick the suggested spelling for one group (see the rules at the top)."""
    counts = variants.value_counts()
    group_keys = {_key(v) for v in counts.index}
    # 1. The data dictionary spelling, if one of the allowed values is in this group
    for option in allowed or []:
        if _key(option) in group_keys:
            return str(option)
    # 2. Longest form first (the full word), then most common, then alphabetical
    ranked = sorted(counts.index, key=lambda v: (-len(_key(v)), -counts[v], str(v)))
    return str(ranked[0])


def find_value_variants(df: pd.DataFrame, variable_types: dict | None = None,
                        allowed: dict | None = None) -> list[dict]:
    """Every group of values that look like different spellings of one value.

    Only category / yes-no columns that hold TEXT are checked
    (numbers such as 0/1 cannot be "spelt" differently).

    Returns a list, one dict per group, for example:
        {"column": "sex", "standard": "Male",
         "variants": {"Male": 40, "M": 3, "male": 1},     # value: how many rows
         "rows_to_change": [3, 7, 10, 25]}               # rows NOT written as "Male"
    """
    allowed = allowed or {}
    types = resolve_types(df, variable_types)
    groups = []
    for col in columns_of_type(types, *GROUP_TYPES):
        if pd.api.types.is_numeric_dtype(df[col]):
            continue                                  # 0/1 codes: nothing to spell
        values = df[col].dropna()
        if values.empty:
            continue
        keys = values.map(_key)
        group_of = _group_keys(sorted(keys.unique()))
        group = keys.map(group_of)                    # one group key per row
        for group_key in sorted(group.unique()):
            in_group = values[group == group_key]
            if in_group.nunique() < 2:
                continue                              # one spelling only: fine
            standard = _choose_standard(in_group, allowed.get(col))
            to_change = in_group[in_group.astype(str) != standard]
            groups.append({
                "column": col,
                "standard": standard,
                "variants": {str(v): int(n) for v, n in in_group.value_counts().items()},
                "rows_to_change": _row_numbers(to_change.index),
            })
    return groups


def standardised_copy(series: pd.Series, groups: list[dict]) -> pd.Series:
    """A temporary COPY of one column with the suggested spellings applied.
    Used only to show 'now' vs 'after standardising' on the issue card.
    The real data is never changed here."""
    copy = series.copy()
    for g in groups:
        if g["column"] == series.name:
            copy.loc[[r - 1 for r in g["rows_to_change"]]] = g["standard"]
    return copy
