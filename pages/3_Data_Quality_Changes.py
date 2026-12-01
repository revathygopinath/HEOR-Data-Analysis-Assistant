"""Data Quality Changes page (V2 Step 6): the analysis copy.

Shows:
  - which changes you approved (with the 'Apply' buttons on the Data Quality page)
  - a before / after table of the changed rows
  - Undo last change, and Reset to the original data
  - the decision log (Step 7): every decision, with time and reason, to download

How it works: we keep the original data AND a list of changes.
The analysis copy = original + changes (tools/analysis_copy.py).
So the original is never changed, and Reset simply empties the list.
"""

import streamlit as st

from tools.analysis_copy import compare_rows, describe_change
from tools.decision_log import log_as_table, log_to_excel
from workflow.session import (get_changes, get_dataset, get_dataset_name, get_decision_log,
                              get_original_dataset, reset_changes, undo_last_change)

st.title("Data quality changes")

original = get_original_dataset()
if original is None:
    st.warning("No dataset yet. Please upload a CSV on the Upload page first.")
    st.stop()

st.write(f"File: **{get_dataset_name()}**")
st.info("Your **original data is never changed**. Changes you approve on the Data Quality "
        "page go into an **analysis copy**. All pages, the AI and the report analyse that copy.")

# Buttons first, so the rest of the page shows the result straight away
left, right = st.columns(2)
if get_changes() and left.button("Undo last change"):
    undo_last_change()
if get_changes() and right.button("Reset to original data", type="primary"):
    reset_changes()

changes = get_changes()
copy = get_dataset()

c1, c2, c3 = st.columns(3)
c1.metric("Rows in original data", len(original))
c2.metric("Rows in analysis copy", len(copy))
c3.metric("Approved changes", len(changes))

st.subheader("1. Approved changes (in order)")
if not changes:
    st.success("No changes. You are analysing the original data.")
else:
    for number, change in enumerate(changes, start=1):
        st.markdown(f"{number}. {describe_change(change)}  \n"
                    f"<small>Issue: {change['issue']}</small>", unsafe_allow_html=True)

    st.subheader("2. Before and after")
    st.caption("Only the cells that are different in the analysis copy.")
    st.dataframe(compare_rows(original, copy, changes).astype(str),
                 hide_index=True, width="stretch")

# ---- Step 7: the decision log ----
st.subheader("3. Decision log")
st.caption("Every decision you made, in order, with the time and your reason. "
           "Undo and Reset add a new line; old lines are never deleted.")
log = get_decision_log()
if not log:
    st.info("No decisions yet. Use 'Apply' or 'Record' on the Data Quality page.")
else:
    st.dataframe(log_as_table(log), width="stretch")
    st.download_button("Download decision log (Excel)", data=log_to_excel(log),
                       file_name="decision_log.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       key="download_log")
