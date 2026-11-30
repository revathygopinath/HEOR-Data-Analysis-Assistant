"""Makes an Excel (.xlsx) copy of the CKD demo data, to test Excel upload.

The workbook has TWO worksheets (tabs), like many real study files:
  - "About"    : a short note about the file (not patient data)
  - "Patients" : the same 303 made-up rows as synthetic_ckd_patients.csv

"About" is the FIRST tab on purpose. In the app you must pick "Patients"
from the worksheet list. This shows why sheet selection is needed.

Run it from the project folder:  python data/make_excel_example.py
"""

from pathlib import Path

import pandas as pd

folder = Path(__file__).parent
patients = pd.read_csv(folder / "synthetic_ckd_patients.csv")

about = pd.DataFrame({
    "About this file": [
        "Synthetic (made-up) CKD demo data. No real patients.",
        "Patient rows are on the 'Patients' worksheet.",
        "Created by data/make_excel_example.py",
    ]
})

out = folder / "synthetic_ckd_patients.xlsx"
# ExcelWriter writes several tables into one workbook, one per sheet.
# pandas uses the openpyxl library to write the .xlsx file.
with pd.ExcelWriter(out, engine="openpyxl") as writer:
    about.to_excel(writer, sheet_name="About", index=False)
    patients.to_excel(writer, sheet_name="Patients", index=False)

print(f"Saved {len(patients)} patient rows to {out} (sheets: About, Patients)")
