"""Downloadable Report: builds the PDF with Tool 5 and offers it as a download.

This page only SHOWS a button. The PDF is built in tools/report.py
(the same function the AI assistant calls). The report itself runs
Tools 1, 2 and 3, so every number in it comes from Python.
"""

import streamlit as st

from tools.data_quality import assess_data_quality
from tools.analysis_package import build_analysis_package
from tools.baseline_table import group_columns
from tools.export import (build_results_excel, build_word_report, comparison_sections,
                          table_sections)
from config.settings import SHOW_P_VALUES
from tools.profiling import profile_dataset
from tools.report import LIMITATIONS, METHODS, generate_report
from ui.ai_explain import show_ai_explanation
from validation.data_dictionary import dictionary_to_rules
from workflow.session import (get_changes, get_chosen_sheet, get_decision_log, get_dataset,
                              get_dataset_name, get_dictionary, get_original_dataset, get_rules,
                              get_uploaded_file, get_variable_types, variable_types_note,
                              data_version_note)

st.title("Downloadable report")
st.caption("A preliminary, exploratory report for human review. Not clinical advice.")

# ---- 1. We need data first ----
df = get_dataset()
if df is None:
    st.warning("No dataset yet. Please upload a CSV on the Upload page first.")
    st.stop()

st.write(f"File: **{get_dataset_name()}**")
st.caption(variable_types_note())
st.caption(data_version_note())

st.markdown(
    """
The PDF report has these parts (the Word report has the same tables, and can be edited):
1. Dataset overview
2. Data quality (with the decision log)
3. Baseline characteristics
4. Charts
5. AI explanation (optional: click "Explain with AI" below first)
6. Methods
7. Assumptions and limitations
"""
)

# ---- 2. Which columns get a chart in the PDF? ----
# Number columns + category columns (IDs and dates are left out)
types = get_variable_types()          # confirmed types, or None = Python's guesses
profile = profile_dataset(df, variable_types=types)
chart_options = profile["numeric_columns"] + profile["categorical_columns"]
chart_columns = st.multiselect(
    "Columns to draw in the report (up to 4 keeps it short)",
    chart_options,
    default=chart_options[:4],
    key="report_columns",
)

# ---- 3. Optional AI explanation for part 5 of the PDF ----
explanation = show_ai_explanation("report")
explanation_text = None
if explanation is not None:
    if explanation.unverified_numbers:
        # The PDF is the thing people keep and share, so we are strict here:
        # an explanation with unchecked numbers does NOT go into the PDF.
        st.error("This explanation is NOT added to the PDF, because some numbers could "
                 "not be checked. Click 'Explain with AI' again to get a new one.")
    else:
        explanation_text = explanation.text
        st.success("This explanation will be added to part 5 of the PDF.")

# ---- Part B Step 7: optionally add a group comparison to all reports ----
group_options = group_columns(df, types)
compare_by, show_p = None, False
if group_options:
    choice = st.selectbox("Compare groups in the report (optional)",
                          ["No comparison"] + group_options, key="report_compare_by",
                          help="Adds the group comparison (95% CIs) and the balance "
                               "table (SMD) to the PDF, Word, Excel and the package.")
    if choice != "No comparison":
        compare_by = choice
        show_p = st.checkbox("Also include statistical tests and p-values",
                             value=SHOW_P_VALUES, key="report_show_p")

# ---- 4. Build the PDF and offer it ----
# Our datasets are small, so building the PDF takes well under a second.
# We build it on every run, so the download button always has the latest version.
st.subheader("Download")
pdf_bytes = generate_report(df, get_dataset_name() or "dataset",
                            explanation=explanation_text,
                            chart_columns=chart_columns,
                            variable_types=types,
                            dictionary=get_dictionary(),
                            rules=get_rules(),
                            changes=get_changes(),
                            decisions=get_decision_log(),
                            compare_by=compare_by, show_p_values=show_p)

st.download_button(
    "Download PDF report",
    data=pdf_bytes,                       # the PDF as bytes, kept in memory (not saved to disk)
    file_name="heor_preliminary_report.pdf",
    mime="application/pdf",               # tells the browser "this is a PDF"
    key="download_report",
)

# ---- Part B Step 3: the same results as an editable Word file and as Excel ----
st.markdown("**Editable versions** (Table 1 and missing data for all patients, plus the "
            "group comparison if you chose one above; "
            "the same AI explanation as the PDF):")
sections = table_sections(df, types, dictionary=get_dictionary())
if compare_by:
    sections += comparison_sections(df, compare_by, types, get_dictionary(), show_p)
ranges, allowed = dictionary_to_rules(get_dictionary())
quality = assess_data_quality(df, types, ranges, allowed, get_rules())
name = get_dataset_name() or "dataset"
word_bytes = build_word_report(sections, name, explanation=explanation_text,
                               quality_summary=quality["summary"],
                               methods=METHODS, limitations=LIMITATIONS)
left, right = st.columns(2)
right.download_button(
    "Download Word report (.docx)",
    data=word_bytes,
    file_name="heor_preliminary_report.docx", key="download_word",
    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
left.download_button(
    "Download results (Excel)", data=build_results_excel(sections, name),
    file_name="heor_results.xlsx", key="download_excel",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ---- Part A feedback Step 5 (added in Part B Step 4): the complete analysis package ----
st.subheader("Complete analysis package")
st.write("One zip with **everything** a reviewer needs to check and repeat this analysis: "
         "the original file, the analysed data, the decision log, your settings (types, "
         "dictionary, rules, approved changes), all results in Excel (including Table 1 and "
         "missing data), the PDF and Word reports, and a `reproduce.py` script that rebuilds "
         "the analysed data and proves it is identical.")
package = build_analysis_package(
    get_original_dataset(), name,
    original_file=get_uploaded_file(), sheet=get_chosen_sheet(),
    changes=get_changes(), decisions=get_decision_log(),
    variable_types=types, dictionary=get_dictionary(), rules=get_rules(),
    report_pdf=pdf_bytes, report_docx=word_bytes,
    compare_by=compare_by, show_p_values=show_p)
st.download_button(
    "Download analysis package (zip)",
    data=package,
    file_name="shree_analysis_package.zip",
    mime="application/zip",
    key="download_package",
)

# ---- 5. Show methods and limitations on screen too ----
with st.expander("Methods used in the report"):
    for line in METHODS:
        st.markdown(f"- {line}")
with st.expander("Assumptions and limitations"):
    for line in LIMITATIONS:
        st.markdown(f"- {line}")
