"""Date checks (Part A feedback, Step 2): are the dates in this file believable?

Dates go wrong in ways that numbers do not. This file checks every column
whose type is "date" (from the Variable Setup page) for four problems:

  1. Cannot be read     "2021-02-30" (no 30 February), "not known", "12/13/2021"
  2. In the future      a diagnosis date of 2031-05-10 (data cannot come from the future)
  3. Too old            before 1900-01-01 (usually a typing error, e.g. 1021 for 2021)
  4. Mixed formats      some dates written "2021-03-05", others "05/03/2021".
                        "05/03/2021" is 5 March in India and the UK, but 3 May in the US.
                        Mixing formats is a common sign that data came from different sources.

How we read a date (written down so anyone can check it):
  - "2021-03-05" / "2021/03/05"  year-month-day (the international standard, ISO 8601)
  - "05/03/2021" / "05-03-2021"  day/month/year by default (day_first=True), as used in
                                  India and the UK. Pass day_first=False for US-style files.
  - anything else, like "5 March 2021": pandas tries to read it; if it cannot, it is
    "cannot be read".

Like every file in tools/: plain Python, no Streamlit, no AI.
It only FINDS and REPORTS. It never changes a date. A human decides.
"""

import re
import warnings
from datetime import date

import numpy as np
import pandas as pd

from tools.variable_types import columns_of_type, resolve_types

EARLIEST_DATE = date(1900, 1, 1)        # older than this = probably a typing error

_YEAR_FIRST = re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$")   # 2021-03-05
_YEAR_LAST = re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})$")    # 05/03/2021

FORMAT_NAMES = {
    "year_first": "year-month-day (e.g. 2021-03-05)",
    "year_last": "day/month/year (e.g. 05/03/2021)",
    "other": "other text (e.g. 5 March 2021)",
}


def _row_numbers(index) -> list[int]:
    """pandas counts rows from 0; people count from 1 (same as everywhere else)."""
    return [int(i) + 1 for i in index]


def _format_of(text: str) -> str:
    if _YEAR_FIRST.match(text):
        return "year_first"
    if _YEAR_LAST.match(text):
        return "year_last"
    return "other"


def _read_one(text: str, kind: str, day_first: bool) -> np.datetime64:
    """Read one text value as a date. Returns a date, or NaT if it cannot be read.

    We build the date with numpy, not pandas: pandas 2 cannot hold years before
    1677 (it gives NaT), so '1021-06-01' would wrongly look "unreadable"
    instead of "too old". numpy's day-precision dates hold any year 1 to 9999.
    """
    if kind == "other":
        with warnings.catch_warnings():               # pandas warns about guessing
            warnings.simplefilter("ignore")
            ts = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=day_first)
        return np.datetime64("NaT", "D") if pd.isna(ts) else np.datetime64(ts.date(), "D")
    if kind == "year_first":
        y, m, d = _YEAR_FIRST.match(text).groups()
    else:
        a, b, y = _YEAR_LAST.match(text).groups()
        d, m = (a, b) if day_first else (b, a)
    try:
        return np.datetime64(date(int(y), int(m), int(d)), "D")
    except ValueError:                                # 30 February, month 13 ...
        return np.datetime64("NaT", "D")


def read_dates(series: pd.Series, day_first: bool = True) -> tuple[pd.Series, pd.Series]:
    """Read a whole column. Returns (dates, formats), both with the same rows.

    dates:   a date per row, NaT where empty or not readable
    formats: "year_first" / "year_last" / "other" per row, None where empty
    A column that is ALREADY stored as dates (e.g. from Excel) is returned as it is.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return series, pd.Series(None, index=series.index, dtype=object)
    text = series.dropna().astype(str).str.strip()
    formats = text.map(_format_of)
    values = np.array([_read_one(t, f, day_first) for t, f in zip(text, formats)],
                      dtype="datetime64[D]").astype("datetime64[s]")   # [s]: years 1 to 9999 fit
    dates = pd.Series(values, index=text.index)
    return dates.reindex(series.index), formats.reindex(series.index)


def check_dates(df: pd.DataFrame, variable_types: dict | None = None,
                today: date | None = None, day_first: bool = True) -> dict:
    """Run the four date checks on every date column.

    today: the reference for "in the future". Normally the real today; tests pass a fixed day.

    Returns {column: {...}}, for example:
        {"diagnosis_date": {
            "n_dates": 250, "earliest": "2015-01-12", "latest": "2023-03-17",
            "unreadable": {"rows": [12], "values": ["2021-02-30"]},
            "future":     {"rows": [40], "values": ["2031-05-10"]},
            "too_old":    {"rows": [77], "values": ["1021-06-01"]},
            "formats":    {"year-month-day (e.g. 2021-03-05)": 247, "day/month/year ...": 3},
            "mixed_formats": True, "minority_rows": [5, 9, 33]}}
    """
    today = pd.Timestamp(today or date.today())
    earliest = pd.Timestamp(EARLIEST_DATE)
    types = resolve_types(df, variable_types)
    result = {}
    for col in columns_of_type(types, "date"):
        series = df[col]
        dates, formats = read_dates(series, day_first)
        filled = series.notna()
        unreadable = filled & dates.isna()
        future = dates > today
        too_old = dates < earliest
        ok = dates[~future & ~too_old].dropna()

        # Formats are counted for READABLE dates only ("not known" has no format;
        # it is already reported as "cannot be read")
        formats = formats.where(dates.notna())
        format_counts = formats.dropna().value_counts()
        mixed = len(format_counts) > 1
        # The rows in the LESS common format(s): those are the ones to check
        main_format = format_counts.index[0] if len(format_counts) else None
        minority = formats.notna() & (formats != main_format) if mixed else filled & False

        result[col] = {
            "n_dates": int(dates.notna().sum()),
            "earliest": ok.min().strftime("%Y-%m-%d") if len(ok) else None,
            "latest": ok.max().strftime("%Y-%m-%d") if len(ok) else None,
            "unreadable": _rows_and_values(series, unreadable),
            "future": _rows_and_values(series, future),
            "too_old": _rows_and_values(series, too_old),
            "formats": {FORMAT_NAMES[f]: int(n) for f, n in format_counts.items()},
            "mixed_formats": bool(mixed),
            "main_format": FORMAT_NAMES[main_format] if main_format else None,
            "minority_rows": _row_numbers(series.index[minority]),
        }
    return result


def _rows_and_values(series: pd.Series, mask: pd.Series) -> dict:
    """Row numbers (from 1) and the values AS WRITTEN in the file."""
    picked = series[mask.fillna(False).astype(bool)]
    return {"rows": _row_numbers(picked.index), "values": [str(v) for v in picked]}


def date_problem_summary(dates: dict) -> list[str]:
    """Short plain-English lines for the data-quality summary."""
    lines = []
    for col, info in dates.items():
        for key, words in (("unreadable", "cannot be read as a date"),
                           ("future", "is in the future"),
                           ("too_old", f"is before {EARLIEST_DATE:%Y-%m-%d}")):
            n = len(info[key]["rows"])
            if n:
                lines.append(f"{col}: {n} {'date' if n == 1 else 'dates'} "
                             f"{words if n == 1 else words.replace('is ', 'are ')}.")
        if info["mixed_formats"]:
            lines.append(f"{col}: dates are written in {len(info['formats'])} different "
                         "formats (check that day and month were not mixed up).")
    return lines
