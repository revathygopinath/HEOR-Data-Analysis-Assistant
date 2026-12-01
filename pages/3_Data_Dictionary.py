"""Data Dictionary page (OPTIONAL): the user gives their own rules for each column.

Three ways to get a dictionary, all ending in the same editable table:
  1. start from a template (column names filled in for you)
  2. upload a dictionary file (.csv or .xlsx)
  3. edit the table right here
Then "Save" checks it with validation/data_dictionary.py.
  - error   -> not saved, please fix
  - warning -> saved, please look at it

The page only SHOWS things and calls functions. The checking lives in
validation/data_dictionary.py (no Streamlit there, so it is easy to test).
The patient data is never changed here.
"""

import streamlit as st

from validation.data_dictionary import (DictionaryError, check_dictionary, dictionary_as_table,
                                        make_template, read_dictionary_file)
from workflow.session import (get_dataset, get_dataset_name, get_dictionary, get_variable_types,
                              save_dictionary)

st.title("Data dictionary (optional)")

df = get_dataset()
if df is None:
    st.warning("No dataset yet. Please upload a CSV on the Upload page first.")
    st.stop()

st.write(f"File: **{get_dataset_name()}**")
st.write(
    "A data dictionary tells the app the **rules of your study**: a readable label, the unit, "
    "the allowed values of a category, and the plausible range of a number. The Data Quality "
    "page then uses **your** rules to find unexpected values."
)
with st.expander("How do I fill it in? (example)"):
    st.markdown(
        """
| column | label | unit | allowed_values | min | max |
|---|---|---|---|---|---|
| age | Age | years | | 0 | 120 |
| sex | Sex | | Male; Female | | |

- **allowed_values**: for category columns. Separate values with `;`
- **min / max**: for number columns. You can fill only one of them.
- Leave a cell empty if you have no rule. Every column is optional.
- Where do the rules come from? Usually from the study's **codebook** or protocol.
  The app cannot guess plausible ranges from the data itself.
"""
    )

saved = get_dictionary()

# ---- 1. Where does the table start from? ----
st.subheader("1. Start from a template or upload a file")
template = make_template(df, get_variable_types())
st.download_button(
    "Download a template (CSV)",
    data=template.to_csv(index=False).encode("utf-8"),
    file_name="data_dictionary_template.csv",
    mime="text/csv",
    help="Column names are filled in. For category columns, the values seen in your data "
         "are filled in too: delete any that should not be allowed.",
)
uploaded = st.file_uploader("Or upload a filled dictionary (.csv or .xlsx)",
                            type=["csv", "xlsx"], key="dictionary_upload")

start_table, source = None, None
if uploaded is not None:
    try:
        start_table = read_dictionary_file(uploaded.name, uploaded.getvalue())
        source = f"uploaded:{uploaded.name}"
        st.success(f"Read **{uploaded.name}**. Check the table below, then press Save.")
    except DictionaryError as err:
        st.error(str(err))
if start_table is None and saved:
    start_table, source = dictionary_as_table(saved), "saved"
if start_table is None:
    start_table, source = template, "template"

# ---- 2. Edit and save ----
st.subheader("2. Check or edit the table, then save")
# The key changes with the source, so a new upload replaces the old edits.
edited = st.data_editor(
    start_table,
    disabled=["column"] if source == "template" else [],
    num_rows="dynamic" if source != "template" else "fixed",
    hide_index=True,
    width="stretch",
    key=f"dictionary_editor_{source}",
)

left, right = st.columns(2)
if left.button("Save data dictionary", type="primary"):
    dictionary, problems = check_dictionary(edited, df)
    errors = [m for level, m in problems if level == "error"]
    for level, message in problems:
        (st.error if level == "error" else st.warning)(message)
    if errors:
        st.error("Not saved. Please fix the rows marked in red, then save again.")
    else:
        save_dictionary(dictionary)
        n_rules = sum(1 for e in dictionary.values()
                      if e["allowed"] or e["min"] is not None or e["max"] is not None)
        st.success(f"Saved. {n_rules} column(s) have a rule. "
                   "The Data Quality page now uses your rules.")

if saved and right.button("Remove data dictionary"):
    save_dictionary(None)
    st.info("Removed. The Data Quality page no longer checks unexpected values.")

# Status at the bottom, so it is up to date after pressing a button.
if get_dictionary():
    st.caption("Status: a data dictionary is saved for this dataset.")
else:
    st.caption("Status: no data dictionary. This is fine: it is optional.")
