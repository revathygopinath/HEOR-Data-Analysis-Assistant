"""Variable Setup page: Python guesses each column's type, the user confirms.

Flow:
1. guess_types() makes a first guess for every column, with a reason.
2. The user can change any type in the table (dropdown in the last column).
3. On "Confirm", check_all_choices() checks each choice against the data.
   - "error"   = the tools could not work with this choice -> not saved
   - "warning" = it works, but please double-check -> saved
4. Confirmed types are saved in session memory for the other pages.

The data itself is NEVER changed here. We only save a label for each column.
"""

import pandas as pd
import streamlit as st

from tools.variable_types import TYPE_MEANINGS, VARIABLE_TYPES, check_all_choices, guess_types
from workflow.session import (get_dataset, get_dataset_name, get_variable_types,
                              save_variable_types)

st.title("Variable setup")

df = get_dataset()
if df is None:
    st.warning("No dataset yet. Please upload a CSV on the Upload page first.")
    st.stop()

st.write(f"File: **{get_dataset_name()}**")
st.write(
    "Python has guessed the type of each column. Please check each one and "
    "change it if it is wrong. The type decides how a column is analysed."
)
with st.expander("What do the types mean?"):
    for kind in VARIABLE_TYPES:
        st.markdown(f"- **{kind}**: {TYPE_MEANINGS[kind]}")

guesses = guess_types(df)
confirmed = get_variable_types()     # None if not confirmed yet for this dataset


def _examples(series: pd.Series) -> str:
    """Up to 3 different example values, so the user can see what is in the column."""
    return ", ".join(str(v) for v in series.dropna().unique()[:3])


table = pd.DataFrame({
    "column": list(df.columns),
    "example values": [_examples(df[c]) for c in df.columns],
    "Python's guess": [guesses[c]["type"] for c in df.columns],
    "why": [guesses[c]["reason"] for c in df.columns],
    # Start from the confirmed type if there is one, otherwise from the guess
    "type": [(confirmed or {}).get(c, guesses[c]["type"]) for c in df.columns],
})

# st.data_editor shows a table the user can edit. Only "type" is editable,
# and only with a dropdown of our 5 types, so no typing mistakes are possible.
edited = st.data_editor(
    table,
    column_config={
        "type": st.column_config.SelectboxColumn("type (your choice)", options=VARIABLE_TYPES,
                                                 required=True),
    },
    disabled=["column", "example values", "Python's guess", "why"],
    hide_index=True,
    width="stretch",
    key="variable_setup_table",
)

if st.button("Confirm variable types", type="primary"):
    chosen = dict(zip(edited["column"], edited["type"]))
    problems = check_all_choices(df, chosen)
    errors = {c: m for c, (level, m) in problems.items() if level == "error"}

    for col, (level, message) in problems.items():
        (st.error if level == "error" else st.warning)(f"**{col}**: {message}")

    if errors:
        st.error("Not saved. Please fix the choices marked in red, then confirm again.")
    else:
        save_variable_types(chosen)
        changed = [c for c in chosen if chosen[c] != guesses[c]["type"]]
        st.success(
            "Saved. "
            + (f"You changed {len(changed)} guess(es): {', '.join(changed)}." if changed
               else "You kept all of Python's guesses.")
        )

# Status at the bottom, so it is up to date after pressing the button.
if get_variable_types():
    st.caption("Status: variable types are confirmed for this dataset. "
               "You can change them and confirm again at any time.")
else:
    st.caption("Status: not confirmed yet. Please check the table and press "
               "**Confirm variable types**.")
