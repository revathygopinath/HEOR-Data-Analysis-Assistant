"""Data Quality Dashboard: shows the problems that Tool 2 finds.

This page only SHOWS results. All the checking happens in
tools/data_quality.py (the same function the AI assistant calls).
Nothing in the data is changed or removed.
"""

import pandas as pd
import streamlit as st

from tools.data_quality import assess_data_quality, plural
from tools.quality_issues import explain_quality_issues
from ui.ai_explain import show_ai_explanation
from ui.issue_cards import show_issue_card
from validation.data_dictionary import dictionary_to_rules
from workflow.session import (get_dataset, get_dataset_name, get_dictionary, get_rules,
                              get_variable_types,
                              variable_types_note, data_version_note)

st.title("Data quality dashboard")
st.caption("Problems are flagged for human review. Your original data is never changed: "
           "'Apply' only changes the analysis copy. "
           "Row numbers count the first patient row as row 1.")

# ---- 1. We need data first ----
df = get_dataset()
if df is None:
    st.warning("No dataset yet. Please upload a CSV or Excel file on the Upload page first.")
    st.stop()

st.write(f"File: **{get_dataset_name()}**")
st.caption(variable_types_note())
st.caption(data_version_note())

# ---- 2. Run Tool 2 (one call, returns a plain dict) ----
ranges, allowed = dictionary_to_rules(get_dictionary())   # None, None = no dictionary
rules = get_rules()                                        # None = no cross-column rules
quality = assess_data_quality(df, get_variable_types(), ranges, allowed, rules)
missing = quality["missing_values"]
duplicates = quality["duplicates"]
unexpected = quality["unexpected_values"]
outliers = quality["outliers"]
variants = quality["value_variants"]
date_checks = quality["date_checks"]
n_date_problems = sum(len(info[k]["rows"]) for info in date_checks.values()
                      for k in ("unreadable", "future", "too_old"))

# ---- 3. Four headline numbers at the top ----
cols_with_missing = [c for c, m in missing.items() if m["count"] > 0]
n_outliers = sum(info["count"] for info in outliers.values())

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Columns with missing values", len(cols_with_missing))
c2.metric("Duplicate rows", duplicates["count"])
# A short "—" (not a long word) so the number boxes are never cut off on small screens
c3.metric("Unexpected values",
          len(unexpected) if quality["unexpected_checked"] else "—",
          help=None if quality["unexpected_checked"] else
          "Not checked: add plausible ranges or allowed values on the Data dictionary page.")
c4.metric("Possible outliers", n_outliers)
c5.metric("Values spelt differently", len(variants))
c6.metric("Date problems", n_date_problems if date_checks else "—",
          help=None if date_checks else "There are no date columns in this file.")
if not quality["unexpected_checked"]:
    st.caption("Unexpected values: — = not checked (no data dictionary yet).")

# ---- 4. Short summary in plain words ----
st.subheader("Summary")
for line in quality["summary"]:
    st.markdown(f"- {line}")

# ---- 5. Details, one section per check ----
st.subheader("1. Missing values")
missing_table = pd.DataFrame(
    [{"column": c, "missing": m["count"], "percent": m["percent"]} for c, m in missing.items()]
)
st.dataframe(missing_table, hide_index=True, width="stretch")

st.subheader("2. Duplicate rows")
if duplicates["count"] == 0:
    st.success("No duplicate rows found.")
else:
    st.write(f"{plural(duplicates['count'], 'row')} "
             f"{'is an exact copy' if duplicates['count'] == 1 else 'are exact copies'} "
             f"of an earlier row:")
    # Row number r is index r - 1 (rows start at 1, pandas starts at 0).
    # We use .loc (by label), not .iloc (by position): in the analysis copy some
    # rows may be excluded, but every row keeps its own row number.
    rows = duplicates["row_numbers"]
    dup_rows = df.loc[[r - 1 for r in rows]].copy()
    dup_rows.index = rows                     # show the same row numbers as the summary
    dup_rows.index.name = "row"
    st.dataframe(dup_rows, width="stretch")

# ---- Part A feedback, Step 4: one row per patient, or many? ----
rep = quality["repeated_records"]
st.markdown("**Patients and visits**")
if rep["patient_column"] is None:
    st.info("No ID column, so the app cannot tell patients apart. If a column holds patient "
            "IDs, set its type to 'id' on the **Variable Setup** page.")
elif not rep["is_longitudinal"]:
    st.success(f"One row per patient ({rep['n_patients']} patients, by {rep['patient_column']}).")
else:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rows", rep["n_rows"])
    k2.metric("Patients", rep["n_patients"])
    k3.metric("Repeat visits (normal)", rep["repeat_visit_rows"] if rep["visit_column"] else "?")
    k4.metric("Same-day conflicts", len(rep["conflicts"]["groups"]) if rep["visit_column"] else "?")
    st.write(rep["note"])
    if rep["visit_column"]:
        st.dataframe(pd.DataFrame([
            {"case": "Same patient, different date", "meaning": "repeat visit: normal, keep",
             "rows": rep["repeat_visit_rows"]},
            {"case": "Same patient, same date, all values equal",
             "meaning": "duplicate: probably entered twice", "rows":
             len(rep["true_duplicates"]["rows"])},
            {"case": "Same patient, same date, some values differ",
             "meaning": "conflict: which value is right?", "rows": len(rep["conflicts"]["rows"])},
        ]), hide_index=True, width="stretch")
    # Review fix A-2: say exactly WHICH pages count patients and which count rows.
    n_extra = rep["n_rows"] - rep["n_patients"]
    n_rep = rep["n_patients_with_repeats"]
    st.warning(f"{n_rep} of {rep['n_patients']} patients {'has' if n_rep == 1 else 'have'} "
               f"more than one row ({rep['n_rows']} rows in total). The analysis pages "
               f"(Descriptive Analysis, Group Comparison, Visualizations), the AI assistant "
               f"and the report count each patient once (their first visit). Only this page "
               f"counts every row, so it can find the repeated rows.")
    # No date column, and every extra row is an exact copy -> probably entered twice
    if not rep["visit_column"] and duplicates["count"] == n_extra:
        st.info(f"Here the extra {plural(n_extra, 'row')} {'is an exact copy' if n_extra == 1 else 'are exact copies'} "
                "of earlier rows (see **2. Duplicate rows**). So they look like data entered "
                "twice, not real repeat visits. You can exclude them in the issue cards below.")

st.subheader("3. Unexpected values")
if not quality["unexpected_checked"]:
    # V2 Step 4: there are no built-in disease rules any more. Rules come from YOU.
    st.info("Not checked. The app needs your rules for this: a plausible range (e.g. age "
            "0 to 120) or allowed values (e.g. Male, Female). Add them on the "
            "**Data Dictionary** page. Very high or low numbers are still flagged below "
            "as possible outliers.")
elif not unexpected:
    st.success("No unexpected values found.")
else:
    unexpected_table = pd.DataFrame(unexpected)
    # The "value" column mixes numbers (age 999) and text (sex "Unknown").
    # A table column must have one type, so we show every value as text.
    unexpected_table["value"] = unexpected_table["value"].astype(str)
    st.dataframe(unexpected_table, hide_index=True, width="stretch")
if quality["unexpected_checked"]:
    st.caption("Plausible ranges and allowed values come from your data dictionary.")

st.subheader("4. Possible outliers (IQR rule)")
outlier_table = pd.DataFrame(
    [{"column": c, "lower_limit": o["lower_limit"], "upper_limit": o["upper_limit"],
      "count": o["count"], "row_numbers": ", ".join(str(r) for r in o["row_numbers"])}
     for c, o in outliers.items()]
)
# Only the columns that HAVE possible outliers go in the table; the rest are named below
with_outliers = outlier_table[outlier_table["count"] > 0] if not outlier_table.empty else outlier_table
if with_outliers.empty:
    st.success("No possible outliers in any number column.")
else:
    st.dataframe(with_outliers, hide_index=True, width="stretch")
clean = [c for c, o in outliers.items() if o["count"] == 0]
if clean:
    # Review fix A-3: say these columns WERE checked (not skipped) and are clean
    st.caption("Also checked, with no possible outliers: " + ", ".join(clean) + ".")
st.caption("A value is a possible outlier if it is below Q1 - 1.5 x IQR or above Q3 + 1.5 x IQR. "
           "Outliers are not always errors. A human should check them.")

# ---- Part A feedback, Step 1: the same value written in different ways ----
st.subheader("5. Same value, different spellings")
if not variants:
    st.success("No values found that are written in different ways.")
else:
    st.write("These values look like the same answer written in different ways "
             "(upper/lower case, extra spaces, or a one-letter short form). "
             "Nothing is changed unless you approve it in the issue cards below.")
    variant_table = pd.DataFrame([
        {"column": g["column"],
         "spellings found (rows)": ", ".join(f"'{v}' ({n})" for v, n in g["variants"].items()),
         "suggested standard": g["standard"],
         "rows to change": len(g["rows_to_change"])}
        for g in variants])
    st.dataframe(variant_table, hide_index=True, width="stretch")
    st.caption("If your data dictionary lists the allowed values, its spelling is suggested. "
               "Otherwise the full word, as it is written most often.")

# ---- Part A feedback, Step 2: dates ----
st.subheader("6. Dates")
if not date_checks:
    st.info("No date columns. If a column holds dates, set its type to 'date' on the "
            "**Variable Setup** page.")
else:
    date_table = pd.DataFrame([
        {"column": col, "readable dates": info["n_dates"],
         "earliest": info["earliest"], "latest": info["latest"],
         "cannot be read": len(info["unreadable"]["rows"]),
         "in the future": len(info["future"]["rows"]),
         "before 1900": len(info["too_old"]["rows"]),
         "formats": "; ".join(f"{name}: {n}" for name, n in info["formats"].items())}
        for col, info in date_checks.items()])
    st.dataframe(date_table.astype(str), hide_index=True, width="stretch")
    st.caption("Earliest and latest leave out dates in the future or before 1900. "
               "Dates like 05/03/2021 are read as day/month/year (India/UK style). "
               "Nothing is changed: each problem has its own card below.")

# ---- Part A feedback, Step 3: cross-column rules ----
st.subheader("7. Cross-column rules")
if not quality["rules_checked"]:
    st.info("Not checked. Add your own rules (for example, discharge date on or after "
            "admission date) at the bottom of the **Data Dictionary** page.")
else:
    rule_table = pd.DataFrame([
        {"rule": r["rule"], "check": r["description"], "rows checked": r["n_rows_checked"],
         "not checked (empty)": r["n_not_checked"], "rows breaking it": r["n_broken"]}
        for r in quality["consistency"]])
    st.dataframe(rule_table, hide_index=True, width="stretch")
    st.caption("Rules come from you, not from the app. A row with an empty value in a rule "
               "cannot be checked, so it is counted as 'not checked'.")

# ---- 8. V2 Step 5: every issue explained, one card each ----
st.subheader("8. Each issue explained")
st.write("For each issue: why it matters, how it changes the results (Python calculates "
         "them with and without the problem rows), and what could be done.")
issues = explain_quality_issues(df, get_variable_types(), ranges, allowed, rules)
if not issues:
    st.success("No issues to explain.")
for issue in issues:
    show_issue_card(issue)

# ---- 7. Optional: ask the AI to explain the results above ----
show_ai_explanation("data_quality")
