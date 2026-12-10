"""Tool 5: Report Generation (PDF with ReportLab).

Puts the results of Tools 1-3 into one PDF, with simple charts,
methods, assumptions and limitations.

It does NOT calculate anything new. It calls the other tools and
writes their answers onto paper. (This is the "middle way" from earlier:
one call runs everything, but the small tools stay separate.)

Charts: ReportLab draws its own simple bar charts, so we need no extra
software. The interactive Plotly charts stay in the Streamlit app.
"""

import html
import io
from datetime import date

import numpy as np
import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from tools.data_quality import assess_data_quality
from tools.descriptive_stats import describe_dataset
from tools.analysis_copy import describe_change
from tools.baseline_table import make_baseline_table, one_row_per_patient
from tools.missing_data import missing_data_summary
from tools.export import comparison_sections
from tools.decision_log import log_as_table
from tools.profiling import profile_dataset
from validation.data_dictionary import dictionary_as_table, dictionary_to_rules

METHODS = [
    "Numbers were calculated with Python (pandas). No number was produced by an AI model.",
    "Each column was analysed by its variable type (numerical, categorical, binary, date "
    "or ID). Python guessed the types; the user could confirm or change them.",
    "Continuous variables: mean (SD) and median [Q1, Q3]. Categorical variables: count (%) "
    "of patients with a value; missing values are shown on their own row.",
    "Missing values were left out of each calculation; the number used (n) is shown. "
    "Missing values were never filled in (no imputation): available-case analysis.",
    "Missing-data flags: 20% or more of patients missing a variable, or a gap of 10 "
    "percentage points or more in missing % between groups of 10 or more patients.",
    "Possible outliers were flagged with the IQR rule (below Q1 - 1.5 x IQR or above Q3 + 1.5 x IQR).",
    "Text values that differ only in upper/lower case or spaces, or that are a one-letter "
    "short form of a word in the same column (e.g. M for Male), were flagged as possibly the "
    "same value. They were only changed if the analyst approved it (see the decision log).",
    "Group comparison (optional): mean or % per group with a 95% CI (t-distribution, or "
    "bootstrap with 2,000 resamples when |skewness| > 1; Wilson for %). Balance was judged "
    "by the standardised mean difference (SMD; above 0.1 = notable). Tests (Welch, "
    "Mann-Whitney, chi-square or Fisher) and p-values are shown only if the analyst asked.",
    "Date columns were checked for dates that cannot be read, dates in the future, dates "
    "before 1900, and mixed date formats. Problem dates were flagged, never changed "
    "automatically.",
]
LIMITATIONS = [
    "This is an exploratory, preliminary analysis. It is not a validated or final result.",
    "The uploaded file was never changed. Unless the analyst approved a change (listed in "
    "section 1 and in the decision log in section 2), duplicates and unexpected values are "
    "still included in the statistics and are listed for human review.",
    "Unexpected values are only checked for columns that have a plausible range or a list "
    "of allowed values in the user's data dictionary. Without a dictionary, only the IQR "
    "outlier rule is used.",
    # V2 Step 8: what the data-quality checks can NOT find yet
    "Cross-column rules (for example, discharge date on or after admission date) are only "
    "checked when the user gives them. The app does not invent rules. Rows with an empty "
    "value in a rule are not checked.",
    "Dates are only checked against fixed limits (not in the future, not before 1900). "
    "A study-specific window (for example, only 2015 to 2023) is not checked yet.",
    "Dates written like 05/03/2021 are read as day/month/year. A file written in US style "
    "(month/day/year) would be misread; mixed formats are flagged for review.",
    "Wrong units are not found directly. For example, a weight entered in pounds instead "
    "of kg is only flagged if it falls outside the plausible range in the data dictionary.",
    "The analysis copy and the decision log are kept only while the app is open in the "
    "browser. Download the analysis package (zip) on the Report page to keep everything.",
    "The decision log records what was done, when and why, but not WHO did it: the app "
    "has no user log-in yet.",
    "Baseline table (Table 1): when a patient has several rows (repeat visits), each "
    "patient is counted once, using their earliest visit date (or their first row if there "
    "is no date column). Later visits are not used in Table 1. Other summaries and charts "
    "still count rows.",
    "Repeat visits are told apart from duplicates using the first ID column and the first "
    "date column. Other visit keys (e.g. visit number) are not used yet.",
    "Missing values were not imputed. If data are not missing at random (for example, a "
    "lab test only done in sicker patients), the available-case results can be biased.",
    "Group comparisons (when added) are unadjusted: a difference between groups can be "
    "caused by other variables (confounding) and does not show cause and effect. With many "
    "comparisons, some differences appear by chance; no correction for multiple testing.",
    "No predictions, economic outcomes or treatment advice are given.",
    "Intended for synthetic or de-identified data only.",
]


# Characters the built-in PDF font cannot draw (they show as a black box),
# swapped for plain ones. AI models like to use these "fancy" characters.
_PLAIN_CHARACTERS = {"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",
                     "\u2014": "-", "\u2212": "-", "\u2018": "'", "\u2019": "'",
                     "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u00a0": " ",
                     "\u202f": " ", "\u2248": "approx. "}


def _safe_text(text: str) -> str:
    """Make outside text (like the AI explanation) safe to put in the PDF.

    1. html.unescape: if the AI wrote codes like &#34; (a code for "), turn them
       back into the real character first, so the reader never sees the code.
    2. Swap fancy characters for plain ones (see above).
    3. html.escape: ReportLab reads <, > and & as formatting commands,
       so a "<" in the text could break the PDF. Escaping turns it into plain text.
       quote=False: leave " and ' as they are (they are safe in a PDF paragraph).
    4. Keep the AI's line breaks (for example bullet points). A PDF paragraph
       ignores normal line breaks, so we turn each one into <br/> (a PDF line break).
    """
    text = html.unescape(text)
    for fancy, plain in _PLAIN_CHARACTERS.items():
        text = text.replace(fancy, plain)
    text = html.escape(text, quote=False)
    return text.replace("\n", "<br/>")


def _simple_table(rows: list[list], col_widths=None) -> Table:
    """A table with a grey header row and thin grid lines."""
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
    ]))
    return t


def _bar_drawing(labels: list[str], heights: list[int], title: str) -> Drawing:
    """A small bar chart drawn by ReportLab."""
    d = Drawing(450, 200)
    chart = VerticalBarChart()
    chart.x, chart.y, chart.width, chart.height = 40, 30, 390, 140
    chart.data = [heights]
    chart.categoryAxis.categoryNames = labels
    chart.categoryAxis.labels.fontSize = 6
    chart.valueAxis.valueMin = 0
    chart.bars[0].fillColor = colors.steelblue
    d.add(chart)
    d.add(String(225, 185, title, fontSize=9, textAnchor="middle"))
    return d


def _histogram_drawing(series: pd.Series, column: str, bins: int = 10) -> Drawing:
    values = series.dropna()
    counts, edges = np.histogram(values, bins=bins)   # numpy does the counting
    labels = [f"{edges[i]:.0f}-{edges[i + 1]:.0f}" for i in range(len(counts))]
    return _bar_drawing(labels, counts.tolist(), f"Distribution of {column} (n = {len(values)})")


def _category_drawing(series: pd.Series, column: str) -> Drawing:
    counts = series.value_counts(dropna=True).sort_index()
    return _bar_drawing([str(x) for x in counts.index], counts.tolist(),
                        f"Patients by {column} (n = {int(counts.sum())})")


def generate_report(df: pd.DataFrame, dataset_name: str = "dataset",
                    explanation: str | None = None,
                    chart_columns: list[str] | None = None,
                    variable_types: dict | None = None,
                    dictionary: dict | None = None,
                    rules: list | None = None,
                    changes: list | None = None,
                    decisions: list | None = None,
                    compare_by: str | None = None,
                    show_p_values: bool = False) -> bytes:
    """Build the PDF and return it as bytes (Streamlit can offer bytes as a download).

    compare_by (Part B Step 7): a group column. If given, section 3 also gets the
    group comparison (CIs) and the balance table (SMD; tests only if show_p_values).

    explanation: text from the AI (Phase 3/4). Until then we leave a placeholder.
    chart_columns: which columns to draw. Default: all number + category columns, max 4.
    decisions: the decision log (V2 Step 7). Printed at the end of section 2.
    """
    profile = profile_dataset(df, variable_types=variable_types)
    ranges, allowed = dictionary_to_rules(dictionary)     # None, None = no dictionary
    quality = assess_data_quality(df, variable_types, ranges, allowed, rules)
    stats = describe_dataset(df, variable_types)

    styles = getSampleStyleSheet()
    H1, H2, P = styles["Title"], styles["Heading2"], styles["BodyText"]
    story = []                                         # everything we put on the pages, in order

    # --- Title ---
    story.append(Paragraph("Preliminary HEOR Data Analysis Report", H1))
    story.append(Paragraph(f"Dataset: {dataset_name} &nbsp;|&nbsp; Date: {date.today()}", P))
    story.append(Paragraph("<b>EXPLORATORY ANALYSIS - for human review, not for decisions.</b>", P))
    story.append(Spacer(1, 12))

    # --- 1. Overview (Tool 1) ---
    story.append(Paragraph("1. Dataset overview", H2))
    # V2 Step 6: say clearly WHICH data was analysed
    if changes:
        story.append(Paragraph(
            f"<b>Data analysed: an analysis copy</b> of the uploaded file with "
            f"{len(changes)} change(s) approved by the analyst. The original file was not "
            "changed. The changes were:", P))
        for change in changes:
            story.append(Paragraph(f"&bull; {_safe_text(describe_change(change))} "
                                   f"(issue: {_safe_text(change['issue'])})", P))
        story.append(Spacer(1, 6))
    else:
        story.append(Paragraph("<b>Data analysed: the original uploaded file</b>, with no "
                               "changes.", P))
    story.append(Paragraph(
        f"{profile['n_rows']} rows and {profile['n_columns']} columns. "
        f"Number columns: {', '.join(profile['numeric_columns']) or 'none'}. "
        f"Category columns: {', '.join(profile['categorical_columns']) or 'none'}. "
        f"Variable types were {profile['types_source']}.", P))
    if dictionary:
        story.append(Spacer(1, 6))
        story.append(Paragraph("Data dictionary given by the user:", P))
        d = dictionary_as_table(dictionary).fillna("")
        story.append(_simple_table([["Column", "Label", "Unit", "Allowed values", "Min", "Max"]]
                                   + d.astype(str).values.tolist()))

    # --- 2. Data quality (Tool 2) ---
    story.append(Paragraph("2. Data quality", H2))
    miss_rows = [["Column", "Missing", "%"]] + [
        [col, m["count"], m["percent"]] for col, m in quality["missing_values"].items()]
    story.append(_simple_table(miss_rows))
    story.append(Spacer(1, 6))
    story.append(Paragraph(f"Plausible ranges and allowed values came from: "
                           f"{quality['rules_source']}.", P))
    # Part A feedback Step 3: the user's cross-column rules and their results
    if quality["consistency"]:
        story.append(Paragraph("Cross-column rules given by the user:", P))
        story.append(_simple_table(
            [["Rule", "Check", "Rows checked", "Not checked (empty)", "Rows breaking it"]]
            + [[r["rule"], r["description"], r["n_rows_checked"], r["n_not_checked"],
                r["n_broken"]] for r in quality["consistency"]]))
        story.append(Spacer(1, 6))
    for line in quality["summary"]:
        story.append(Paragraph(f"&bull; {_safe_text(line)}", P))
    story.append(Paragraph(quality["note"], P))

    # V2 Step 7: the decision log, so a reader can see what was decided and why
    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>Decision log</b> (data-quality decisions made by the analyst, "
                           "in order):", P))
    if decisions:
        cell = styles["BodyText"].clone("cell", fontSize=7, leading=8)   # small text that wraps
        log = log_as_table(decisions)
        rows = [["No.", "Time", "Decision", "Issue", "Action", "Rows", "Reason"]]
        for number, entry in log.iterrows():
            rows.append([number] + [Paragraph(_safe_text(str(entry[c])), cell) for c in
                                    ("time", "decision", "issue", "action", "rows", "reason")])
        table = _simple_table(rows, col_widths=[20, 52, 42, 100, 100, 32, 105])  # fits the page
        table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))     # text starts at the top
        story.append(table)
    else:
        story.append(Paragraph("No decisions were recorded.", P))

    # --- 3. Baseline characteristics (Tool 3) ---
    story.append(Paragraph("3. Baseline characteristics", H2))
    # Part B Step 1: the per-patient Table 1 (each patient counted once)
    table1 = make_baseline_table(df, variable_types, dictionary=dictionary)
    story.append(Paragraph(_safe_text(table1["baseline_rule"]), P))
    story.append(_simple_table([table1["columns"]] + [[r[c] for c in table1["columns"]]
                                                      for r in table1["rows"]],
                               col_widths=[200, 180]))
    # Part B Step 2: missing data for the same patients, and how it was handled
    missing = missing_data_summary(df, variable_types, dictionary=dictionary)
    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>Missing data</b> (patients with no value, n (%)):", P))
    story.append(_simple_table([missing["columns"]] + [[r[c] for c in missing["columns"]]
                                                       for r in missing["rows"]],
                               col_widths=[200, 180]))
    for flag in missing["flags"]:
        story.append(Paragraph(f"&bull; {_safe_text(flag)}", P))
    story.append(Paragraph(f"<i>How missing data were handled:</i> "
                           f"{_safe_text(missing['handling_statement'])}", P))

    # Part B Step 7: the group comparison, if the analyst chose a group column
    if compare_by:
        small = ParagraphStyle("small", parent=P, fontSize=7, leading=8)
        for section in comparison_sections(df, compare_by, variable_types, dictionary,
                                           show_p_values):
            table = section.table.drop(columns=["Method"], errors="ignore")  # fits the page
            story.append(Spacer(1, 6))
            story.append(Paragraph(f"<b>{_safe_text(section.title)}</b>", P))
            width = 480 / len(table.columns)
            rows = [[Paragraph(_safe_text(str(c)), small) for c in table.columns]]
            rows += [[Paragraph(_safe_text(str(v)), small) for v in row]
                     for row in table.astype(str).values.tolist()]
            story.append(_simple_table(rows, col_widths=[width] * len(table.columns)))
            for note in section.notes:
                story.append(Paragraph(f"<i>{_safe_text(note)}</i>", small))

    # --- 4. Charts ---
    story.append(Paragraph("4. Charts", H2))
    if chart_columns is None:
        chart_columns = (profile["numeric_columns"] + list(stats["categorical_summary"]))[:4]
    # Review fix A-4: charts count each patient once, like Table 1
    patients, counting_rule = one_row_per_patient(df, variable_types)
    story.append(Paragraph(_safe_text(counting_rule), P))
    for col in chart_columns:
        if col not in df.columns:
            continue
        if profile["variable_types"][col] == "numerical":
            story.append(_histogram_drawing(patients[col], col))
        elif profile["variable_types"][col] in ("categorical", "binary"):
            story.append(_category_drawing(patients[col], col))
        # date and id columns are not drawn

    # --- 5. AI explanation ---
    story.append(Paragraph("5. Explanation (exploratory)", H2))
    if explanation:
        story.append(Paragraph(
            "<i>Written by an AI model from the tool results above. Every number in it "
            "was checked automatically against the Python results. Please review.</i>", P))
        story.append(Paragraph(_safe_text(explanation), P))
    else:
        story.append(Paragraph("No AI explanation added yet.", P))

    # --- 6. Methods, 7. Assumptions and limitations ---
    story.append(Paragraph("6. Methods", H2))
    for line in METHODS:
        story.append(Paragraph(f"&bull; {line}", P))
    story.append(Paragraph("7. Assumptions and limitations", H2))
    for line in LIMITATIONS:
        story.append(Paragraph(f"&bull; {line}", P))

    # Write the PDF into memory (not to disk) and return the bytes
    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, title="HEOR preliminary report").build(story)
    return buffer.getvalue()
