"""Makes a demo file for Part A feedback Step 2: date problems.

It starts from the synthetic diabetes (T2D) file and changes a FEW dates
ON PURPOSE in the diagnosis_date column (row numbers as the app shows them):
    row 6:  2021-02-30   cannot be read (there is no 30 February)
    row 13: not known    cannot be read (a word, not a date)
    row 21: 2031-05-10   in the future
    row 34: 1021-06-01   before 1900 (typing error for 2021?)
    rows 41, 42, 43:     the same dates, but written day/month/year (15/03/2020)
                         -> "mixed formats"
No real patients. The original synthetic_t2d_patients.csv is not changed.

Run it from the project folder:  python data/make_date_demo.py
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
df = pd.read_csv(HERE / "synthetic_t2d_patients.csv")

# pandas position = app row number - 1
df.loc[5, "diagnosis_date"] = "2021-02-30"
df.loc[12, "diagnosis_date"] = "not known"
df.loc[20, "diagnosis_date"] = "2031-05-10"
df.loc[33, "diagnosis_date"] = "1021-06-01"
for i in (40, 41, 42):                       # same date, other way of writing it
    y, m, d = df.loc[i, "diagnosis_date"].split("-")
    df.loc[i, "diagnosis_date"] = f"{d}/{m}/{y}"

out = HERE / "synthetic_t2d_date_demo.csv"
df.to_csv(out, index=False)
print(f"Saved {out.name}: {len(df)} rows with 7 planted date problems.")
