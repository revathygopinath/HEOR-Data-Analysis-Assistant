"""Group Comparison (Part B Step 5): each variable per group, with 95% confidence intervals.

This page only SHOWS results. All the maths happens in tools/group_comparison.py.
Step 6 added the statistical tests and the SMD (tools/group_tests.py).
Step 7 added "Explain with AI" (and the AI tool and report section elsewhere).
"""

import streamlit as st

from config.settings import SHOW_P_VALUES
from tools.baseline_table import group_columns
from tools.export import build_results_excel, comparison_sections
from tools.group_comparison import (BOOT_METHOD, T_METHOD, WILSON_METHOD, compare_groups,
                                    comparison_as_dataframe)
from tools.group_tests import SMD_LIMIT, group_tests, group_tests_as_dataframe
from ui.ai_explain import show_ai_explanation
from workflow.session import (get_dataset, get_dataset_name, get_dictionary,
                              get_variable_types, variable_types_note, data_version_note)

st.title("Group comparison")
st.caption("Each patient is counted once (as in Table 1). Exploratory only: not clinical "
           "advice, no predictions.")

# ---- 1. We need data first ----
df = get_dataset()
if df is None:
    st.warning("No dataset yet. Please upload a CSV or Excel file on the Upload page first.")
    st.stop()

st.write(f"File: **{get_dataset_name()}**")
st.caption(variable_types_note())
st.caption(data_version_note())

# ---- 2. Which groups? ----
options = group_columns(df, get_variable_types())
if not options:
    st.info("There is no category or yes/no column with 2 to 8 values, so there are no "
            "groups to compare.")
    st.stop()
group_by = st.selectbox("Compare groups of", options, key="compare_group",
                        help="Only category or yes/no columns with 2 to 8 values are listed.")

# ---- 3. The table (Python calculates everything) ----
comparison = compare_groups(df, group_by, get_variable_types(), get_dictionary())
table = comparison_as_dataframe(comparison)
st.subheader("Mean or % per group, with 95% confidence intervals")
# A small group is easy to miss in the notes, so it gets a yellow box right above the table
for note in comparison["notes"]:
    if note.startswith("Small group"):
        st.warning(note)
st.dataframe(table, hide_index=True, width="stretch")
for note in comparison["notes"]:
    if not note.startswith("Small group"):
        st.caption(note)

# ---- 4. How to read it ----
with st.expander("How to read a 95% confidence interval (CI)"):
    st.markdown(
        "- **62.2 (59.1 to 65.3)**: the best estimate is 62.2; the true value is very likely "
        "between 59.1 and 65.3.\n"
        "- **Narrow** CI = precise (many patients, little spread). **Wide** CI = uncertain.\n"
        "- If two groups' CIs **overlap a lot**, the difference may just be chance. "
        "The tests below check this properly.\n"
        f"- **{T_METHOD}**: numbers with a roughly symmetric shape.\n"
        f"- **{BOOT_METHOD}**: skewed numbers (for example costs).\n"
        f"- **{WILSON_METHOD}**: percentages; always stays between 0% and 100%.")

# ---- 5. Part B Step 6: tests and balance (is it real? is it big?) ----
st.subheader("Tests and balance between groups")
tests = group_tests(df, group_by, get_variable_types(), get_dictionary())
show_p = st.checkbox("Show statistical tests and p-values", value=SHOW_P_VALUES,
                     key="show_p_values",
                     help="Many real-world-evidence papers show only the SMD and the "
                          "confidence intervals. Untick to hide the tests.")
tests_table = group_tests_as_dataframe(tests, show_p_values=show_p)
if tests["rows"]:
    st.dataframe(tests_table, hide_index=True, width="stretch")
if tests["notable"]:
    st.warning(f"Notable differences (SMD > {SMD_LIMIT:g}) between the groups in: "
               f"**{', '.join(tests['notable'])}**. If you later compare outcomes between "
               "these groups, these differences could explain part of it (confounding).")
elif len(tests["groups_compared"]) == 2:
    st.success(f"No notable differences (all SMD <= {SMD_LIMIT:g}): the groups look "
               "balanced on these variables.")
for note in tests["notes"][1:]:            # notes[0] (the baseline rule) is shown above
    st.caption(note)

with st.expander("How to read the p-value and the SMD"):
    st.markdown(
        "- **p-value: is it real?** How likely is a difference this big if the groups were "
        "really the same? **p < 0.05**: unlikely to be chance alone.\n"
        "- **SMD: is it big?** The difference measured in standard deviations, so age and "
        f"eGFR can be compared. **Above {SMD_LIMIT:g}**: a notable difference.\n"
        "- They can disagree. With many patients, a tiny difference gets a small p-value. "
        "With few patients, a big difference can get a large p-value. That is why both are "
        "shown.\n"
        "- **Difference (95% CI)**: group 1 minus group 2. If the interval includes 0, "
        "there may be no real difference.")

# ---- 6. Download ----
sections = comparison_sections(df, group_by, get_variable_types(), get_dictionary(), show_p)
st.download_button("Download (Excel)", build_results_excel(sections, get_dataset_name()
                                                           or "dataset"),
                   file_name="shree_group_comparison.xlsx", key="comparison_xlsx",
                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ---- 7. Part B Step 7: ask the AI to explain this comparison ----
# The AI gets the same Python results (CIs, SMDs, flags; p-values only if shown above).
show_ai_explanation("comparison", tool_inputs={"group_by": group_by,
                                               "include_p_values": show_p})
