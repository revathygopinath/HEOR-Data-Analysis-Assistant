"""Part B Step 3: export the results to Excel and to an EDITABLE Word document.

Why two formats?
  - Excel (.xlsx): for analysts. Every table on its own sheet, easy to check,
    filter or copy into another analysis.
  - Word (.docx): for the report or the paper. The PDF cannot be edited, but a
    Word file can: the analyst can fix wording, add a company logo, or paste
    Table 1 straight into a manuscript. The tables are REAL Word tables, not pictures.

Both files are built from the SAME dicts the page shows (make_baseline_table and
missing_data_summary), so every number is identical to the app and the PDF.

Later Part B steps (group comparisons, resource use, costs) add their tables as
new "sections": build_results_excel and build_word_report take a list of sections,
so a new step adds one item to the list and nothing here has to be rewritten.

Like every file in tools/: plain Python, no Streamlit, no AI. Files are built in
memory and returned as bytes (Streamlit offers bytes as a download).
"""

import io
from dataclasses import dataclass, field
from datetime import date

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from tools.baseline_table import baseline_as_dataframe, make_baseline_table
from tools.group_comparison import compare_groups, comparison_as_dataframe
from tools.group_tests import group_tests, group_tests_as_dataframe
from tools.missing_data import missing_as_dataframe, missing_data_summary

EXPLORATORY = "EXPLORATORY ANALYSIS - for human review, not for decisions."
EXCEL_SHEET_NAME_MAX = 31          # Excel refuses longer sheet names


@dataclass
class Section:
    """One table for the exports: a title, the table, and the sentences under it."""
    title: str                      # "Table 1. Baseline characteristics"
    sheet: str                      # Excel sheet name, max 31 characters: "Table 1"
    table: pd.DataFrame
    notes: list = field(default_factory=list)


def table_sections(df: pd.DataFrame, variable_types: dict | None = None,
                   group_by: str | None = None, dictionary: dict | None = None) -> list:
    """The Part B tables so far: Table 1 (Step 1) and Missing data (Step 2)."""
    table1 = make_baseline_table(df, variable_types, group_by=group_by, dictionary=dictionary)
    missing = missing_data_summary(df, variable_types, group_by=group_by,
                                   dictionary=dictionary)
    return [
        Section("Table 1. Baseline characteristics", "Table 1",
                baseline_as_dataframe(table1), table1["notes"]),
        Section("Table 2. Missing data (patients with no value, n (%))", "Missing data",
                missing_as_dataframe(missing),
                missing["notes"][1:] + missing["flags"]
                + ["How missing data were handled: " + missing["handling_statement"]]),
    ]


def comparison_sections(df: pd.DataFrame, group_by: str, variable_types: dict | None = None,
                        dictionary: dict | None = None, show_p_values: bool = False) -> list:
    """Part B Steps 5-7: the group comparison (95% CIs) and the tests/SMD table."""
    comparison = compare_groups(df, group_by, variable_types, dictionary)
    tests = group_tests(df, group_by, variable_types, dictionary)
    sections = [Section(f"Group comparison by {group_by} (mean or %, 95% CI)",
                        "Group comparison", comparison_as_dataframe(comparison),
                        comparison["notes"][1:])]
    if tests["rows"]:
        sections.append(Section(f"Balance between groups by {group_by} (SMD"
                                + (", tests" if show_p_values else "") + ")",
                                "Tests and SMD",
                                group_tests_as_dataframe(tests, show_p_values),
                                tests["notes"][1:]))
    return sections


# ---------------------------------------------------------------------------
# 1. Excel
# ---------------------------------------------------------------------------

def _is_heading_row(row: pd.Series) -> bool:
    """In Table 1, a variable's first row ('age') has a label and empty cells."""
    return all(str(v) == "" for v in row.iloc[1:])


def build_results_excel(sections: list, dataset_name: str = "dataset") -> bytes:
    """One sheet per section + an 'About' sheet (file, date, notes). Returns .xlsx bytes."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        about = [["File", dataset_name], ["Date", str(date.today())], ["Status", EXPLORATORY],
                 ["", ""]]
        for s in sections:
            about.append([s.title, ""])
            about += [["", note] for note in s.notes]
        pd.DataFrame(about, columns=["Item", "Value"]).to_excel(writer, sheet_name="About", index=False)

        for s in sections:
            # Row 1 = title, row 2 = empty, table from row 3 (startrow counts from 0)
            s.table.to_excel(writer, sheet_name=s.sheet[:EXCEL_SHEET_NAME_MAX],
                             index=False, startrow=2)
            sheet = writer.sheets[s.sheet[:EXCEL_SHEET_NAME_MAX]]
            sheet["A1"] = s.title
            sheet["A1"].font = Font(bold=True, size=12)
            _style_sheet(sheet, s.table, first_table_row=3)
            below = len(s.table) + 5                      # a blank row, then the notes
            for i, note in enumerate(s.notes):
                sheet.cell(row=below + i, column=1, value=note).font = Font(italic=True)
        _style_about(writer.sheets["About"])
    return buffer.getvalue()


def _style_sheet(sheet, table: pd.DataFrame, first_table_row: int) -> None:
    """Bold, shaded header; bold variable headings; readable column widths."""
    header_fill = PatternFill("solid", fgColor="DDEBF7")
    for col in range(1, len(table.columns) + 1):
        cell = sheet.cell(row=first_table_row, column=col)
        cell.font, cell.fill = Font(bold=True), header_fill
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for i, (_, row) in enumerate(table.iterrows()):
        if _is_heading_row(row):
            sheet.cell(row=first_table_row + 1 + i, column=1).font = Font(bold=True)
    for col, name in enumerate(table.columns, start=1):
        longest = max([len(str(name))] + [len(str(v)) for v in table[name]])
        sheet.column_dimensions[get_column_letter(col)].width = min(max(12, longest + 2), 45)


def _style_about(sheet) -> None:
    sheet.column_dimensions["A"].width = 45
    sheet.column_dimensions["B"].width = 100
    for cell in sheet[1]:
        cell.font = Font(bold=True)


# ---------------------------------------------------------------------------
# 2. Word (editable)
# ---------------------------------------------------------------------------

def _add_word_table(doc: Document, table: pd.DataFrame) -> None:
    """A real Word table: header row in bold, variable headings in bold."""
    word_table = doc.add_table(rows=1, cols=len(table.columns))
    word_table.style = "Table Grid"                 # simple lines; easy to restyle in Word
    for cell, name in zip(word_table.rows[0].cells, table.columns):
        cell.text = ""
        cell.paragraphs[0].add_run(str(name)).bold = True
    for _, row in table.iterrows():
        cells = word_table.add_row().cells
        heading = _is_heading_row(row)
        for i, (cell, value) in enumerate(zip(cells, row)):
            # Table 1 indents its statistics with spaces ("    Mean (SD)"). Word
            # shows leading spaces poorly, so we use a real indent instead.
            text = str(value)
            paragraph = cell.paragraphs[0]
            if i == 0 and text.startswith(" "):
                paragraph.paragraph_format.left_indent = Pt(10)
            elif i > 0:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.add_run(text.strip()).bold = heading and i == 0
    for row in word_table.rows:                      # 9 pt fits 4 group columns on a page
        for cell in row.cells:
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(9)


def build_word_report(sections: list, dataset_name: str = "dataset",
                      explanation: str | None = None, quality_summary: list | None = None,
                      methods: list | None = None, limitations: list | None = None) -> bytes:
    """An editable Word report with the tables. Returns .docx bytes.

    quality_summary: the plain-English lines of the data-quality check (optional).
    explanation: an AI explanation that passed the number check (optional).
    methods / limitations: the same lists the PDF uses (tools/report.py).
    """
    doc = Document()
    doc.add_heading("Preliminary HEOR Data Analysis Report", level=0)
    doc.add_paragraph(f"Dataset: {dataset_name}    Date: {date.today()}")
    doc.add_paragraph().add_run(EXPLORATORY).bold = True

    # No section numbers: the tables already have numbers ("Table 1"), and the
    # analyst will often move or delete sections in Word.
    if quality_summary:
        doc.add_heading("Data quality (summary)", level=1)
        for line in quality_summary:
            doc.add_paragraph(line, style="List Bullet")

    for s in sections:
        doc.add_heading(s.title, level=1)
        _add_word_table(doc, s.table)
        for note in s.notes:
            doc.add_paragraph().add_run(note).italic = True

    doc.add_heading("Explanation (exploratory)", level=1)
    if explanation:
        doc.add_paragraph().add_run(
            "Written by an AI model from the tool results. Every number in it was checked "
            "automatically against the Python results. Please review.").italic = True
        doc.add_paragraph(explanation)
    else:
        doc.add_paragraph("No AI explanation added.")

    for title, lines in (("Methods", methods), ("Assumptions and limitations", limitations)):
        if lines:
            doc.add_heading(title, level=1)
            for line in lines:
                doc.add_paragraph(line, style="List Bullet")

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
