"""Makes a MADE-UP CKD hospital admissions dataset (Part A feedback, Step 3).

Why a new file? The CKD and T2D files have ONE row per patient and no
admission or discharge dates, so cross-column rules had nothing to check.
Here every row is ONE HOSPITAL STAY, and a patient can have several stays
(we will use that in Step 4: repeat visits vs true duplicates).

No real patients. Planted problems (row numbers as the app shows them):
    rows 8, 27, 61:  discharge_date BEFORE admission_date
    rows 15, 44:     age_at_ckd_diagnosis HIGHER than age
    row 32:          a Male patient with pregnant = Yes
The matching rules are in data/synthetic_admissions_rules.csv.

Step 4 adds two rows AT THE END (so the row numbers above do not move):
    row 90: an exact copy of row 3            -> same patient, same date: a TRUE DUPLICATE
    row 91: row 5 again, but egfr is different -> same patient, same date: a CONFLICT
All other repeated patients are normal REPEAT VISITS (different admission dates).

Run it from the project folder:  python data/make_admissions_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(seed=11)     # fixed seed = same data every time
N_PATIENTS = 60
HERE = Path(__file__).parent

rows = []
for p in range(1, N_PATIENTS + 1):
    sex = rng.choice(["Male", "Female"])
    age = int(rng.integers(40, 85))
    age_dx = age - int(rng.integers(0, 15))
    egfr = round(float(rng.normal(40, 12)), 1)
    first = pd.Timestamp("2021-01-01") + pd.Timedelta(days=int(rng.integers(0, 600)))
    for stay in range(int(rng.choice([1, 2, 3], p=[0.5, 0.3, 0.2]))):   # 1 to 3 stays
        admit = first + pd.Timedelta(days=int(stay * rng.integers(60, 200)))
        length = int(rng.integers(1, 15))
        rows.append({
            "patient_id": f"CKD-{p:03d}",
            "admission_date": admit.strftime("%Y-%m-%d"),
            "discharge_date": (admit + pd.Timedelta(days=length)).strftime("%Y-%m-%d"),
            "age": age, "age_at_ckd_diagnosis": age_dx, "sex": sex,
            "pregnant": "No" if sex == "Male" or age > 50 else rng.choice(["No", "Yes"], p=[0.9, 0.1]),
            "egfr": egfr,
        })
df = pd.DataFrame(rows)

# Planted problems (pandas position = app row number - 1)
for i in (7, 26, 60):                              # discharge before admission
    df.loc[i, "discharge_date"] = (pd.Timestamp(df.loc[i, "admission_date"])
                                   - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
for i in (14, 43):                                 # diagnosed "older" than they are now
    df.loc[i, "age_at_ckd_diagnosis"] = df.loc[i, "age"] + 6
row_32 = 31                                        # this stay is a Male patient
assert df.loc[row_32, "sex"] == "Male"
df.loc[row_32, "pregnant"] = "Yes"                 # male + pregnant

# Step 4: a true duplicate and a same-day conflict, added at the end
copy_of_3 = df.loc[[2]]
conflict_of_5 = df.loc[[4]].assign(egfr=df.loc[4, "egfr"] + 6.0)
df = pd.concat([df, copy_of_3, conflict_of_5], ignore_index=True)

df.to_csv(HERE / "synthetic_admissions.csv", index=False)

rules = pd.DataFrame([
    {"rule": "Discharge on or after admission", "column": "discharge_date", "check": ">=",
     "compare_to": "admission_date", "if_column": "", "if_value": ""},
    {"rule": "Diagnosis age not above current age", "column": "age_at_ckd_diagnosis",
     "check": "<=", "compare_to": "age", "if_column": "", "if_value": ""},
    {"rule": "Male patients cannot be pregnant", "column": "pregnant", "check": "!=",
     "compare_to": "Yes", "if_column": "sex", "if_value": "Male"},
])
rules.to_csv(HERE / "synthetic_admissions_rules.csv", index=False)
print(f"Saved synthetic_admissions.csv ({len(df)} stays, {N_PATIENTS} patients; "
      "planted 6 rule breaks, 1 duplicate, 1 conflict) and synthetic_admissions_rules.csv")
