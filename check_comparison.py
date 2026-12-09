"""Part B Step 5 check: see the group comparison with 95% confidence intervals.
Run:  python check_comparison.py                  (compares by diabetes)
      python check_comparison.py ckd_stage        (or any other group column)
The page for this comes in Step 7. Until then, this script shows the result.
"""

import sys

import pandas as pd

from tools.group_comparison import comparison_as_dataframe, compare_groups

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

group = sys.argv[1] if len(sys.argv) > 1 else "diabetes"
df = pd.read_csv("data/synthetic_ckd_patients.csv")
comparison = compare_groups(df, group)

print(comparison_as_dataframe(comparison).to_string(index=False))
print()
for note in comparison["notes"]:
    print("-", note)
