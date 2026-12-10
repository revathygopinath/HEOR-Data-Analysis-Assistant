"""Descriptive Analysis: shows the statistics that Tool 3 calculates.

This page only SHOWS results. All the maths happens in
tools/descriptive_stats.py, tools/baseline_table.py (Part B Step 1) and
tools/missing_data.py (Part B Step 2),
the same functions the AI assistant calls.
"""

import pandas as pd
import streamlit as st

from tools.baseline_table import (baseline_as_dataframe, group_columns, make_baseline_table,
                                  one_row_per_patient)
from tools.descriptive_stats import describe_dataset
from tools.export import build_results_excel, build_word_report, table_sections
from tools.missing_data import missing_as_dataframe, missing_data_summary
from tools.report import LIMITATIONS, METHODS
from ui.ai_explain import show_ai_explanation
from workflow.session import (get_dataset, get_dataset_name, get_dictionary,
                              get_variable_types,
                              variable_types_note, data_version_note)

st.title("Descriptive analysis")
st.caption("Descriptive statistics only. Missing values are left out of each calculation. "
           "Results are exploratory and are not clinical advice.")

# ---- 1. We need data first ----
df = get_dataset()
if df is None:
    st.warning("No dataset yet. Please upload a CSV or Excel file on the Upload page first.")
    st.stop()

st.write(f"File: **{get_dataset_name()}**")
st.caption(variable_types_note())
st.caption(data_version_note())

# ---- 2. Run Tool 3 (one call, returns a plain dict) ----
# Review fix A-4: the summaries use the SAME patients as Table 1 (each patient once),
# so section 1 and section 4 never show two different numbers for the same question.
patients, counting_rule = one_row_per_patient(df, get_variable_types())
stats = describe_dataset(patients, get_variable_types())
numeric = stats["numeric_summary"]          # {column: {n, mean, sd, ...}}
categorical = stats["categorical_summary"]  # {column: {n, missing, levels}}

# ---- 3. Baseline characteristics ("Table 1"), ONE ROW PER PATIENT ----
st.subheader("1. Baseline characteristics (Table 1)")
st.write("Each patient is counted **once**. Number columns: mean (SD) and median "
         "[Q1, Q3]. Category columns: n (%) of patients with a value.")
NO_GROUP = "(no split: Overall only)"
choice = st.selectbox("Split the table by", [NO_GROUP] + group_columns(df, get_variable_types()),
                      key="baseline_group",
                      help="Only category or yes/no columns with 2 to 8 values are listed.")
table = make_baseline_table(df, get_variable_types(),
                            group_by=None if choice == NO_GROUP else choice,
                            dictionary=get_dictionary())
baseline_df = baseline_as_dataframe(table)
st.dataframe(baseline_df, hide_index=True, width="stretch")
for note in table["notes"]:
    st.caption(note)
st.download_button("Download Table 1 (CSV)", baseline_df.to_csv(index=False),
                   file_name="baseline_table.csv", mime="text/csv", key="baseline_csv")

# ---- Part B Step 2: missing data for the SAME patients and groups as Table 1 ----
st.subheader("2. Missing data (Table 1 patients)")
st.write("How many patients have **no value** in each variable, and how many have a "
         "value in every variable. Uses the same split as Table 1.")
missing = missing_data_summary(df, get_variable_types(),
                               group_by=None if choice == NO_GROUP else choice,
                               dictionary=get_dictionary())
missing_df = missing_as_dataframe(missing)
st.dataframe(missing_df, hide_index=True, width="stretch")
for flag in missing["flags"]:
    st.warning(flag)
st.info("**How missing data were handled:** " + missing["handling_statement"])
for note in missing["notes"][1:]:          # notes[0] (the baseline rule) is shown above
    st.caption(note)
st.download_button("Download missing-data table (CSV)", missing_df.to_csv(index=False),
                   file_name="missing_data.csv", mime="text/csv", key="missing_csv")

# ---- Part B Step 3: both tables as Excel and as an editable Word file ----
st.markdown("**Download both tables** (Table 1 + missing data, with the same split):")
sections = table_sections(df, get_variable_types(),
                          group_by=None if choice == NO_GROUP else choice,
                          dictionary=get_dictionary())
name = get_dataset_name() or "dataset"
left, right = st.columns(2)
left.download_button("Excel (.xlsx)", build_results_excel(sections, name),
                     file_name="shree_tables.xlsx", key="tables_xlsx",
                     mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
right.download_button("Word, editable (.docx)",
                      build_word_report(sections, name, methods=METHODS,
                                        limitations=LIMITATIONS),
                      file_name="shree_tables.docx", key="tables_docx",
                      mime="application/vnd.openxmlformats-officedocument."
                           "wordprocessingml.document")
st.caption("The tables below (3 and 4) use the same patients as Table 1: " + counting_rule)

# ---- 4. Number columns: one row per column ----
st.subheader("3. Number columns")
if not numeric:
    st.info("This dataset has no number columns.")
else:
    # orient="index" -> each column name becomes a row of the table
    numeric_table = pd.DataFrame.from_dict(numeric, orient="index")
    numeric_table.index.name = "column"
    st.dataframe(numeric_table, width="stretch")
    st.caption("n = values used. missing = empty cells left out. "
               "sd = standard deviation (how spread out the values are). "
               "q1 / q3 = the values that 25% / 75% of patients are below.")

# ---- 5. Category columns: pick one to see its counts ----
st.subheader("4. Category columns")
if not categorical:
    st.info("This dataset has no category columns.")
else:
    column = st.selectbox("Choose a column", list(categorical), key="cat_column")
    info = categorical[column]
    levels_table = pd.DataFrame(
        [{"value": level, "count": v["count"], "percent": v["percent"]}
         for level, v in info["levels"].items()]
    )
    st.dataframe(levels_table, hide_index=True, width="stretch")
    st.caption(f"n = {info['n']} patients with a value, {info['missing']} missing. "
               "Percentages use n (the patients with a value).")

st.info(stats["note"])

# ---- 6. Optional: ask the AI to explain the results above ----
show_ai_explanation("descriptive")
