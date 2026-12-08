"""Makes a demo file for Part A feedback Step 1: the same value written in different ways.

It starts from the normal synthetic CKD file and changes a FEW cells ON PURPOSE,
the way real study files often look when several people typed the data:
    sex:       "M", "male", "Male " (extra space), "F", "female"
    diabetes:  "yes", "Y", "NO"
No real patients. The original synthetic_ckd_patients.csv is not changed.

Run it from the project folder:  python data/make_spelling_demo.py
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
df = pd.read_csv(HERE / "synthetic_ckd_patients.csv")

# Row numbers here are pandas positions (0 = first patient = "row 1" in the app).
# We only change a cell to another spelling of the SAME answer it already has.
males = df.index[df["sex"] == "Male"]
females = df.index[df["sex"] == "Female"]
df.loc[males[[2, 9]], "sex"] = "M"
df.loc[males[15], "sex"] = "male"
df.loc[males[21], "sex"] = "Male "          # a space at the end: hard to see!
df.loc[females[[4, 12]], "sex"] = "F"
df.loc[females[18], "sex"] = "female"

yes = df.index[df["diabetes"] == "Yes"]
no = df.index[df["diabetes"] == "No"]
df.loc[yes[[3, 8]], "diabetes"] = "yes"
df.loc[yes[11], "diabetes"] = "Y"
df.loc[no[6], "diabetes"] = "NO"

out = HERE / "synthetic_ckd_spelling_demo.csv"
df.to_csv(out, index=False)
print(f"Saved {out.name}: {len(df)} rows. Planted 7 sex and 4 diabetes spelling variants.")
