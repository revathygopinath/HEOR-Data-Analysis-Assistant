"""Visualizations: the user picks a chart and a column, Tool 4 draws it.

This page only SHOWS charts. The charts are made in
tools/visualization.py (the same function the AI assistant calls).
"""

import pandas as pd
import streamlit as st

from tools.baseline_table import one_row_per_patient
from tools.profiling import profile_dataset
from tools.visualization import ChartError, make_chart
from workflow.session import (get_dataset, get_dataset_name, get_variable_types,
                              variable_types_note, data_version_note)

MAX_CATEGORIES = 20     # a bar chart with more bars than this is hard to read

st.title("Visualizations")
st.caption("Charts show the data as it is. Missing values are left out. "
           "Charts are exploratory and are not clinical advice.")

# ---- 1. We need data first ----
df = get_dataset()
if df is None:
    st.warning("No dataset yet. Please upload a CSV or Excel file on the Upload page first.")
    st.stop()

st.write(f"File: **{get_dataset_name()}**")
st.caption(variable_types_note())
st.caption(data_version_note())

# ---- 2. Which columns can go in which chart? (Tool 1 tells us the types) ----
types = get_variable_types()          # confirmed types, or None = Python's guesses
profile = profile_dataset(df, variable_types=types)
number_cols = profile["numeric_columns"]
# Category columns = categorical + binary (IDs and dates are left out).
# We also skip columns with too many different values for a readable bar chart.
category_cols = [c for c in profile["categorical_columns"]
                 if df[c].nunique(dropna=True) <= MAX_CATEGORIES]

CHART_TYPES = {
    "Histogram (spread of a number column)": "histogram",
    "Bar chart (count of each category)": "bar",
    "Box plot (median, quartiles and outliers)": "box",
}

# ---- 3. The user's choices ----
choice = st.radio("Chart type", list(CHART_TYPES), key="chart_type")
chart_type = CHART_TYPES[choice]

# A histogram and a box plot need a number column. A bar chart needs a category column.
options = category_cols if chart_type == "bar" else number_cols
if not options:
    st.info("This dataset has no suitable columns for this chart type.")
    st.stop()

# V2: no favourite column (V1 started on eGFR, which only CKD data has).
column = st.selectbox("Column", options, key="chart_column")

group_by = None
if chart_type == "box" and category_cols:
    picked = st.selectbox("Split by group (optional)", ["(no split)"] + category_cols,
                          key="chart_group")
    group_by = None if picked == "(no split)" else picked

# One extreme value (e.g. a BMI of 250) can squash the whole box plot. The analyst can
# zoom the axis to the normal range; the outliers are NOT removed, only outside the view.
zoom = chart_type == "box" and st.checkbox(
    "Zoom in on the main values (outliers stay in the data, just outside the view)",
    key="chart_zoom")

# ---- 4. Ask Tool 4 for the chart and show it ----
try:
    # Review fix A-4: charts count each patient once, like Table 1
    patients, counting_rule = one_row_per_patient(df, types)
    fig = make_chart(patients, chart_type, column, group_by, variable_types=types)
except ChartError as err:          # e.g. wrong column type: show a message, do not crash
    st.error(str(err))
else:
    if zoom:
        values = pd.to_numeric(patients[column], errors="coerce").dropna()
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        inside = values[(values >= low) & (values <= high)]
        pad = (inside.max() - inside.min()) * 0.05 or 1
        fig.update_yaxes(range=[inside.min() - pad, inside.max() + pad])
        st.info(f"Zoomed in: {int((values < low).sum() + (values > high).sum())} possible "
                f"outlier(s) of {column} are outside this view (IQR rule). They are still "
                "in the data and in all results.")
    st.plotly_chart(fig, key="main_chart")
    st.caption(f"{int(patients[column].notna().sum())} patients have a value for {column}. "
               "Hover over the chart to see exact numbers. " + counting_rule)
