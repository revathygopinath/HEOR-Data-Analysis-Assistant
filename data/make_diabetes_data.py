"""Makes a small MADE-UP type 2 diabetes (T2D) dataset for testing.

Why a second dataset? To prove SHREE is not "a CKD app". The column names,
units and categories here are all different from the CKD file, and no
code in the app knows about them.

No real patients. Like the CKD file, it has planted problems ON PURPOSE.
It also has columns that are tricky to TYPE, to test the Variable Setup page:
  - insulin_use is coded 0/1         -> binary, even though it is numbers
  - treatment_line is coded 1/2/3    -> a category, even though it is numbers
  - diagnosis_date is text like 2019-04-12 -> a date

Run it from the project folder:  python data/make_diabetes_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(seed=7)     # fixed seed = same data every time
N = 250

dates = pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 3000, N), unit="D")

df = pd.DataFrame({
    "subject_id": [f"T2D-{i:03d}" for i in range(1, N + 1)],
    "age_years": rng.integers(35, 85, N),
    "gender": rng.choice(["F", "M"], N),
    "bmi": rng.normal(31, 5, N).clip(18, 50).round(1),
    "hba1c_percent": rng.normal(7.8, 1.2, N).clip(5.5, 13).round(1),
    "fasting_glucose_mmol": rng.normal(8.5, 2, N).clip(4, 20).round(1),
    "smoking_status": rng.choice(["Never", "Former", "Current"], N, p=[0.5, 0.3, 0.2]),
    "insulin_use": rng.choice([0, 1], N, p=[0.7, 0.3]),
    "treatment_line": rng.choice([1, 2, 3], N, p=[0.5, 0.35, 0.15]),
    "diagnosis_date": dates.strftime("%Y-%m-%d"),
    "region": rng.choice(["North", "South", "East", "West"], N),
})

# Planted problems (the Data Quality page should find them):
df.loc[rng.choice(N, 12, replace=False), "hba1c_percent"] = np.nan   # missing HbA1c
df.loc[rng.choice(N, 6, replace=False), "bmi"] = np.nan              # missing BMI
df.loc[rng.choice(N, 20, replace=False), "smoking_status"] = np.nan  # missing smoking
df.loc[3, "bmi"] = 250.0                 # impossible BMI (typing error for 25.0?)
df.loc[8, "hba1c_percent"] = 58.0        # HbA1c in mmol/mol, not % (wrong unit)
df.loc[15, "gender"] = "Female"          # same meaning as "F", written differently
df = pd.concat([df, df.iloc[[30, 31]]], ignore_index=True)   # 2 duplicate rows

out = Path(__file__).parent / "synthetic_t2d_patients.csv"
df.to_csv(out, index=False)
print(f"Saved {len(df)} rows to {out}")
