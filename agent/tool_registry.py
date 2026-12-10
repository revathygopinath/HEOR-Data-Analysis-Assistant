"""Step 3: the "menu" of tools we show the AI, and the "kitchen" that runs them.

How tool calling sees our tools:
- The AI never sees our Python code. It only reads a MENU: for each tool,
  a name, a description ("when to use me") and the inputs it accepts.
- When the AI picks a tool, it sends back the name + inputs as text.
- run_tool() below checks those inputs, runs the real Python function,
  and returns a SHORT result that we send back to the AI.

Why short? Groq's free plan allows about 8,000 tokens per minute.
So we send counts and summaries, never the whole table.

Pydantic: each tool's inputs are described by a small Pydantic class.
That one class does two jobs:
  1. it makes the "inputs" part of the menu (model_json_schema), and
  2. it checks the AI's inputs before we run anything (model_validate).
"""

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from tools.baseline_table import make_baseline_table, one_row_per_patient
from tools.group_comparison import compare_groups
from tools.group_tests import SMD_LIMIT, group_tests
from tools.missing_data import missing_data_summary
from tools.data_quality import assess_data_quality
from tools.descriptive_stats import summarize_categorical, summarize_numeric
from tools.profiling import profile_dataset
from tools.quality_issues import explain_quality_issues
from tools.report import generate_report
from tools.variable_types import GROUP_TYPES, NUMBER_TYPES, resolve_types
from tools.visualization import ChartError, make_chart
from validation.data_dictionary import dictionary_to_rules

MAX_LIST = 10    # never send the AI more than 10 row numbers / problems per list


# ---------------------------------------------------------------------------
# Things the AI cannot "read" (a chart, a PDF) are kept here for the web page.
# The AI only gets told "chart created" or "report created".
# ---------------------------------------------------------------------------
@dataclass
class ToolOutputs:
    charts: list = field(default_factory=list)   # Plotly figures, newest last
    report_pdf: bytes | None = None
    dataset_name: str = "dataset"                # shown on the PDF (set by the agent)
    data_changes: list = field(default_factory=list)   # approved changes (listed on the PDF)
    decisions: list = field(default_factory=list)      # the decision log (printed on the PDF)


# ---------------------------------------------------------------------------
# 1. The inputs of each tool (Pydantic classes)
# ---------------------------------------------------------------------------
class NoInputs(BaseModel):
    """This tool needs no inputs; it always uses the uploaded dataset."""


class DescribeInputs(BaseModel):
    columns: list[str] | None = Field(
        default=None,
        description="Column names to summarise. Leave empty to summarise all columns.")


class ChartInputs(BaseModel):
    chart_type: Literal["histogram", "bar", "box"] = Field(
        description="histogram = spread of a number column; bar = counts of a category "
                    "column; box = number column, optionally split by a category column.")
    column: str = Field(description="The column to plot.")
    group_by: str | None = Field(
        default=None, description="Only for box plots: a category column to split by.")


class BaselineInputs(BaseModel):
    group_by: str | None = Field(
        default=None,
        description="Optional category or yes/no column to split the table by "
                    "(for example 'diabetes'). Leave empty for one Overall column.")


class CompareInputs(BaseModel):
    group_by: str = Field(
        description="The category or yes/no column that defines the groups to compare "
                    "(for example 'diabetes' or 'ckd_stage').")
    include_p_values: bool = Field(
        default=False,
        description="True only if the user asks for statistical tests, p-values or "
                    "'significance'. By default only SMDs and confidence intervals are given.")


class ReportInputs(BaseModel):
    explanation: str = Field(
        description="A short, plain-English, exploratory summary for the report. "
                    "Use ONLY numbers that came from earlier tool results. "
                    "No treatment advice, no predictions, no economic outcomes.")


# ---------------------------------------------------------------------------
# 2. Small wrappers: run the Phase 2 tool, then make the answer SHORT for the AI
# ---------------------------------------------------------------------------
# V2: every wrapper also gets
#   "types":      the user's confirmed variable types (None = Python's guesses)
#   "dictionary": the user's data dictionary         (None = no dictionary)
def _run_profile(df, inputs, outputs, types, dictionary, rules=None):
    p = profile_dataset(df, sample_rows=3, variable_types=types)
    result = {k: p[k] for k in ("n_rows", "n_columns", "variable_types", "types_source",
                                "numeric_columns", "categorical_columns", "date_columns",
                                "id_columns", "sample_records")}
    # V2 Step 6: tell the AI if it is looking at the original or an analysis copy
    result["data_version"] = (f"analysis copy with {len(outputs.data_changes)} approved "
                              "change(s); the original file is unchanged"
                              if outputs.data_changes else "original data, no changes")
    if dictionary:
        # Labels and units the USER wrote, so the AI may use them (e.g. "Age (years)")
        result["labels_and_units"] = {c: {"label": e["label"], "unit": e["unit"]}
                                      for c, e in dictionary.items() if e["label"] or e["unit"]}
    return result


def _run_quality(df, inputs, outputs, types, dictionary, rules=None):
    ranges, allowed = dictionary_to_rules(dictionary)
    q = assess_data_quality(df, types, ranges, allowed, rules)
    return {
        # only columns that HAVE missing values, to keep it short
        "missing_values": {c: m for c, m in q["missing_values"].items() if m["count"] > 0},
        "duplicates": {"count": q["duplicates"]["count"],
                       "row_numbers": q["duplicates"]["row_numbers"][:MAX_LIST]},
        "unexpected_values": q["unexpected_values"][:MAX_LIST],
        "n_unexpected_values": len(q["unexpected_values"]),
        "unexpected_values_checked": q["unexpected_checked"],
        "plausibility_rules_from": q["rules_source"],
        "outliers": {c: {"count": o["count"], "lower_limit": o["lower_limit"],
                         "upper_limit": o["upper_limit"]}
                     for c, o in q["outliers"].items()},
        # Part A feedback Step 1: the same value written in different ways
        "value_variants": [{"column": g["column"], "variants": g["variants"],
                            "suggested_standard": g["standard"],
                            "n_rows_to_change": len(g["rows_to_change"])}
                           for g in q["value_variants"][:MAX_LIST]],
        # Part A feedback Step 2: date problems per date column (counts + first rows)
        "date_checks": {c: {"readable_dates": d["n_dates"], "earliest": d["earliest"],
                            "latest": d["latest"],
                            "n_unreadable": len(d["unreadable"]["rows"]),
                            "n_in_future": len(d["future"]["rows"]),
                            "n_before_1900": len(d["too_old"]["rows"]),
                            "formats": d["formats"]}
                        for c, d in q["date_checks"].items()},
        # Part A feedback Step 3: the user's cross-column rules
        "cross_column_rules_checked": q["rules_checked"],
        "cross_column_rules": [{k: r[k] for k in ("rule", "description", "n_rows_checked",
                                                  "n_not_checked", "n_broken")}
                               for r in q["consistency"][:MAX_LIST]],
        # Part A feedback Step 4: repeat visits vs same-day duplicates / conflicts
        "patients_and_visits": {k: q["repeated_records"][k] for k in (
            "patient_column", "visit_column", "n_rows", "n_patients",
            "n_patients_with_repeats", "rows_per_patient", "repeat_visit_rows", "note")}
        | {"n_same_day_duplicate_rows": len(q["repeated_records"]["true_duplicates"]["rows"]),
           "n_same_day_conflicts": len(q["repeated_records"]["conflicts"]["groups"])},
        "summary": q["summary"],
        "note": q["note"],
    }


def _run_issues(df, inputs, outputs, types, dictionary, rules=None):
    ranges, allowed = dictionary_to_rules(dictionary)
    issues = explain_quality_issues(df, types, ranges, allowed, rules)
    for issue in issues:                                  # keep the message short
        issue["row_numbers"] = issue["row_numbers"][:MAX_LIST]
        issue.pop("changes", None)                        # page buttons only, not for the AI
        issue.pop("replace_with", None)
        issue.pop("later_rows", None)
    return {
        "issues": issues[:MAX_LIST],
        "n_issues": len(issues),
        "note": "Nothing has been changed. Each issue lists possible actions; the analyst "
                "decides. The 'with' and 'without' numbers were calculated by Python.",
    }


def _run_describe(df, inputs, outputs, types, dictionary, rules=None):
    cols = inputs.columns or list(df.columns)
    unknown = [c for c in cols if c not in df.columns]
    if unknown:
        raise ValueError(f"Unknown column(s) {unknown}. Available: {list(df.columns)}")
    kinds = resolve_types(df, types)
    num_cols = [c for c in cols if kinds[c] in NUMBER_TYPES]
    cat_cols = [c for c in cols if kinds[c] in GROUP_TYPES]     # dates and IDs are skipped
    # Review fix A-4: same patients as Table 1 (each patient counted once)
    patients, counting_rule = one_row_per_patient(df, types)
    return {
        "numeric_summary": summarize_numeric(patients, num_cols),
        "categorical_summary": summarize_categorical(patients, cat_cols),
        "counting": counting_rule,
        "note": "Missing values were left out of each calculation. Descriptive only.",
    }


def _run_missing(df, inputs, outputs, types, dictionary, rules=None):
    m = missing_data_summary(df, types, group_by=inputs.group_by, dictionary=dictionary)
    return {
        # only variables that HAVE missing values, to keep it short
        "missing_by_variable": [v for v in m["variables"] if v["missing"] > 0],
        "n_variables_checked": len(m["variables"]),
        "n_patients": m["n_patients"],
        "complete_data": m["complete"],
        "flags": m["flags"],
        "how_missing_data_were_handled": m["handling_statement"],
        "notes": m["notes"],
    }


def _run_compare(df, inputs, outputs, types, dictionary, rules=None):
    """Part B Step 7: CIs per group + SMD/differences (+ tests if asked), kept SHORT."""
    comparison = compare_groups(df, inputs.group_by, types, dictionary)
    tests = group_tests(df, inputs.group_by, types, dictionary)
    by_variable = {}
    for r in comparison["results"]:
        name = r["variable"] + (f" = {r['level']}" if r["kind"] == "percent" else "")
        by_variable[name] = {
            "summary": "mean" if r["kind"] == "mean" else "% of patients",
            "per_group": {g: (f"{v['estimate']} ({v['ci_low']} to {v['ci_high']})"
                              if v["ci_low"] is not None else v["estimate"])
                          for g, v in r["groups"].items()}}
    for t in tests["results"]:
        if "smd" in t:                                         # numbers
            entry = by_variable.get(t["variable"], {})
            entry["smd"] = None if t["smd"] is None else abs(t["smd"])
            entry["difference"] = t.get("difference")
            if inputs.include_p_values:
                entry["test"], entry["p_value"] = t["test"], t["p_value"]
        else:                                                  # categories
            for level, smd in (t.get("smd_per_value") or {}).items():
                key = f"{t['variable']} = {level}"
                if key in by_variable:
                    by_variable[key]["smd"] = None if smd is None else abs(smd)
            # A category has one SMD PER VALUE, not one "overall" SMD. We give the
            # largest, so the AI does not have to pick one (or call one "overall").
            values = [abs(v) for v in (t.get("smd_per_value") or {}).values() if v is not None]
            whole = {"largest_smd_of_its_values": max(values) if values else None}
            if inputs.include_p_values:
                whole.update(test=t["test"], p_value=t["p_value"])
            by_variable[f"{t['variable']} (whole variable)"] = whole
    # Differences for category values (percentage points) are only in the table rows:
    # a header row "<variable>, %" is followed by one row per value.
    if len(tests["groups_compared"]) == 2:
        difference_column = tests["columns"][1]
        categories = iter([t["variable"] for t in tests["results"] if "smd" not in t])
        current = None
        for row in tests["rows"]:
            if not row[difference_column] and row["Characteristic"].endswith(", %"):
                current = next(categories, None)
            elif current and row["Characteristic"].startswith(" "):
                key = f"{current} = {row['Characteristic'].strip()}"
                if key in by_variable and row[difference_column]:
                    by_variable[key]["difference_percentage_points"] = row[difference_column]
    return {
        "group_by": inputs.group_by,
        "groups_compared": tests["groups_compared"],
        "n_patients": comparison["n_patients"],
        "difference_is": (f"{tests['groups_compared'][0]} minus {tests['groups_compared'][1]}"
                          if len(tests["groups_compared"]) == 2 else "only for 2 groups"),
        "variables": by_variable,
        "notable_smd_above_" + str(SMD_LIMIT): tests["notable"],
        "notes": comparison["notes"][:2] + tests["notes"][1:3],
    }


def _run_baseline(df, inputs, outputs, types, dictionary, rules=None):
    table = make_baseline_table(df, types, group_by=inputs.group_by, dictionary=dictionary)
    cols = table["columns"]
    return {
        "columns": cols,
        # rows as short lists (not dicts) to save tokens
        "rows": [[row[c] for c in cols] for row in table["rows"]],
        "n_patients": table["n_patients"],
        "n_rows_in_file": table["n_rows_in_file"],
        "notes": table["notes"],
    }


def _run_chart(df, inputs, outputs, types, dictionary, rules=None):
    patients, counting_rule = one_row_per_patient(df, types)    # each patient once
    fig = make_chart(patients, inputs.chart_type, inputs.column, inputs.group_by,
                     variable_types=types)
    outputs.charts.append(fig)
    return {"chart_created": True, "title": fig.layout.title.text, "counting": counting_rule,
            "note": "The chart is shown to the user on screen. You cannot see it, so do "
                    "not describe its shape. Use describe_dataset for numbers."}


def _run_report(df, inputs, outputs, types, dictionary, rules=None):
    outputs.report_pdf = generate_report(df, dataset_name=outputs.dataset_name,
                                         changes=outputs.data_changes,
                                         decisions=outputs.decisions,
                                         explanation=inputs.explanation,
                                         variable_types=types, dictionary=dictionary,
                                         rules=rules)
    return {"report_created": True,
            "note": "The PDF is ready for the user to download from the page."}


# ---------------------------------------------------------------------------
# 3. The menu: name -> (description, inputs class, function)
#    The description is VERY important: it is how the AI decides which tool to use.
# ---------------------------------------------------------------------------
TOOLS = {
    "profile_dataset": (
        "Overview of the uploaded dataset: number of rows and columns, the variable type "
        "of each column (numerical, categorical, binary, date, id) and 3 sample rows.",
        NoInputs, _run_profile),
    "assess_data_quality": (
        "Data-quality check: missing values per column, duplicate rows, unexpected "
        "values (outside plausible ranges or not in allowed categories; only checked when "
        "the user gave a data dictionary), possible outliers (IQR rule) and the same "
        "value written in different ways (e.g. M / Male / male), and date problems "
        "(cannot be read, in the future, before 1900, mixed formats), and rows that break "
        "the user's cross-column rules (e.g. discharge before admission), and, when a "
        "patient has several rows, repeat visits vs same-day duplicates or conflicts. "
        "Only reports "
        "problems; never changes data.",
        NoInputs, _run_quality),
    "explain_quality_issues": (
        "Explain each data-quality issue one by one: why it matters, how it changes the "
        "results (n, mean, median, SD or category counts WITH and WITHOUT the problem "
        "rows, calculated by Python) and the possible actions. Use this when the user "
        "asks why an issue matters, what its effect is, or what could be done about it.",
        NoInputs, _run_issues),
    "describe_dataset": (
        "Descriptive statistics / baseline characteristics. Numbers: n, missing, mean, "
        "SD, median, Q1, Q3, min, max. Categories: count and percent of each value.",
        DescribeInputs, _run_describe),
    "missing_data_summary": (
        "Missing data for the Table 1 patients (one row per patient): number and percent "
        "of patients with NO value per variable, overall and optionally per group; how many "
        "patients have complete data; flags for a lot missing or missing much more often in "
        "one group; and how missing data were handled (no imputation, available-case).",
        BaselineInputs, _run_missing),
    "baseline_table": (
        "Baseline characteristics table ('Table 1') counted PER PATIENT (one row per "
        "patient: their first visit), optionally split by a category column. Use this for "
        "'baseline characteristics', 'Table 1' or 'compare patients by <group>'. "
        "Descriptive only: no p-values.",
        BaselineInputs, _run_baseline),
    "compare_groups": (
        "Compare 2 or more groups of patients (one row per patient): mean or % per group "
        "with 95% confidence intervals, the difference between 2 groups with its 95% CI, "
        "and the standardised mean difference (SMD; above 0.1 = notable). Use for 'compare "
        "patients by <group>', 'are the groups balanced/similar', 'is there a difference "
        "between <groups>'. Methods are chosen by a fixed rule. Tests and p-values only "
        "when include_p_values is true.",
        CompareInputs, _run_compare),
    "make_chart": (
        "Draw ONE chart for the user: histogram, bar chart or box plot.",
        ChartInputs, _run_chart),
    "generate_report": (
        "Create the downloadable PDF report (overview, data quality, baseline table, "
        "charts, methods, limitations) with your short exploratory explanation in it.",
        ReportInputs, _run_report),
}


def get_tool_schemas() -> list[dict]:
    """The menu in the standard "function" format that Groq (and OpenAI) understand."""
    menu = []
    for name, (description, inputs_class, _) in TOOLS.items():
        menu.append({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": inputs_class.model_json_schema(),
            },
        })
    return menu


def run_tool(name: str, arguments: dict | None, df: pd.DataFrame,
             outputs: ToolOutputs, variable_types: dict | None = None,
             dictionary: dict | None = None, rules: list | None = None) -> dict:
    """Run one tool the AI asked for. NEVER crashes: problems come back as {"error": ...}
    so the AI can read the problem, and fix its request or explain it to the user.

    variable_types: the types the user confirmed (None = use Python's guesses).
    dictionary: the user's data dictionary (None = no dictionary).
    rules: the user's cross-column rules (None = no rules).
    The AI does NOT choose these. They come from the Variable Setup page."""
    if name not in TOOLS:
        return {"error": f"There is no tool called '{name}'. Tools: {list(TOOLS)}"}
    if arguments is None:
        return {"error": "The tool inputs were not valid JSON. Please try again."}

    _, inputs_class, function = TOOLS[name]
    try:
        inputs = inputs_class.model_validate(arguments)      # Pydantic checks the inputs
    except ValidationError as err:
        return {"error": f"Invalid inputs for {name}: {err.errors(include_url=False)}"}

    try:
        return function(df, inputs, outputs, variable_types, dictionary, rules)
    except (ChartError, ValueError, KeyError) as err:        # expected, "user-level" problems
        return {"error": str(err)}
    except Exception as err:                                 # anything unexpected
        return {"error": f"The tool {name} failed: {type(err).__name__}: {err}"}
