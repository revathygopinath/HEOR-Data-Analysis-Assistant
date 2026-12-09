"""Part B Step 6: statistical tests, the SMD and the difference between groups.

Two questions, two numbers:
  p-value  "IS IT REAL?"  How likely is a difference this big if the groups were
                           really the same, and it was only luck? Small p (< 0.05)
                           = probably not luck.
  SMD      "IS IT BIG?"   The difference measured in standard deviations, so it can
                           be compared across variables (age in years, eGFR in mL/min).
                           |SMD| > 0.1 = a notable difference (a common rule in RWE).

Why both? With 10,000 patients a tiny, unimportant difference gets p < 0.001.
With 20 patients a large difference can get p = 0.3. The p-value depends on the
number of patients; the SMD does not. RWE papers often show only the SMD.
So p-values can be switched off (config/settings.py: SHOW_P_VALUES).

The test is CHOSEN BY A WRITTEN RULE (the Part B plan's rule table), never by the AI:

  Variable                 2 groups              3 or more groups
  number, symmetric        Welch t-test          one-way ANOVA
  number, skewed           Mann-Whitney U        Kruskal-Wallis
  category / yes-no        chi-square test, or Fisher's exact test for a 2x2 table
                           with an expected count below 5

For 2 groups we also give the DIFFERENCE with a 95% CI:
  mean (symmetric): Welch CI       mean (skewed): bootstrap CI
  % (categories):   Newcombe's method (built from the two Wilson intervals)

Same patients as Table 1. Plain Python, no Streamlit, no AI. Data not changed.
"""

import math

import numpy as np
import pandas as pd
from scipy import stats

from tools.baseline_table import BaselineError, _label, _num, group_columns, one_row_per_patient
from tools.group_comparison import (BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, CONFIDENCE,
                                    proportion_ci_wilson, shape_of)
from tools.variable_types import GROUP_TYPES, NUMBER_TYPES, resolve_types

SMD_LIMIT = 0.1           # |SMD| above this = a notable difference
P_LIMIT = 0.05            # p below this = "unlikely to be chance alone"
MIN_EXPECTED = 5          # chi-square needs expected counts of 5 or more
MIN_VALUES = 2            # a group needs 2+ values to take part in a test


# ---------------------------------------------------------------------------
# 1. Small building blocks (each tested on its own)
# ---------------------------------------------------------------------------

def smd_means(a: pd.Series, b: pd.Series) -> float | None:
    """(mean A - mean B) / sqrt((SD A^2 + SD B^2) / 2)."""
    a, b = a.dropna().astype(float), b.dropna().astype(float)
    if len(a) < 2 or len(b) < 2:
        return None
    pooled = math.sqrt((a.var() + b.var()) / 2)
    return 0.0 if pooled == 0 else float((a.mean() - b.mean()) / pooled)


def smd_proportions(p1: float, p2: float) -> float | None:
    """(p1 - p2) / sqrt((p1(1-p1) + p2(1-p2)) / 2), with p as 0 to 1."""
    pooled = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
    return 0.0 if pooled == 0 else float((p1 - p2) / pooled)


def welch_difference_ci(a: pd.Series, b: pd.Series) -> tuple[float, float, float] | None:
    """Mean A - mean B, with the Welch 95% CI. Returns (difference, low, high)."""
    a, b = a.dropna().astype(float), b.dropna().astype(float)
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = a.var() / len(a), b.var() / len(b)
    diff = float(a.mean() - b.mean())
    if va + vb == 0:
        return diff, diff, diff
    # Welch-Satterthwaite degrees of freedom
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = float(stats.t.ppf(0.5 + CONFIDENCE / 2, df)) * math.sqrt(va + vb)
    return diff, diff - half, diff + half


def bootstrap_difference_ci(a: pd.Series, b: pd.Series) -> tuple[float, float, float] | None:
    """Mean A - mean B, with a percentile bootstrap 95% CI (each group resampled)."""
    a = a.dropna().astype(float).to_numpy()
    b = b.dropna().astype(float).to_numpy()
    if len(a) < 2 or len(b) < 2:
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means_a = rng.choice(a, size=(BOOTSTRAP_RESAMPLES, len(a))).mean(axis=1)
    means_b = rng.choice(b, size=(BOOTSTRAP_RESAMPLES, len(b))).mean(axis=1)
    diffs = means_a - means_b
    alpha = (1 - CONFIDENCE) / 2
    return (float(a.mean() - b.mean()), float(np.quantile(diffs, alpha)),
            float(np.quantile(diffs, 1 - alpha)))


def newcombe_difference_ci(x1: int, n1: int, x2: int, n2: int
                           ) -> tuple[float, float, float] | None:
    """% A - % B with Newcombe's 95% CI (method 10), in percentage points."""
    if n1 == 0 or n2 == 0:
        return None
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = (v / 100 for v in proportion_ci_wilson(x1, n1))
    l2, u2 = (v / 100 for v in proportion_ci_wilson(x2, n2))
    d = p1 - p2
    low = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    high = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return 100 * d, 100 * low, 100 * high


def format_p(p: float | None) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "-"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------------------
# 2. Choosing and running the test (the rule table)
# ---------------------------------------------------------------------------

def run_number_test(parts: list, shape: str) -> tuple[str, str, float | None]:
    """parts = one Series per group. Returns (test name, reason, p-value)."""
    k = len(parts)
    if shape == "skewed":
        if k == 2:
            return ("Mann-Whitney U", "2 groups, skewed values",
                    float(stats.mannwhitneyu(*parts, alternative="two-sided").pvalue))
        return ("Kruskal-Wallis", f"{k} groups, skewed values", float(stats.kruskal(*parts).pvalue))
    if k == 2:
        return ("Welch t-test", "2 groups, roughly symmetric values",
                float(stats.ttest_ind(*parts, equal_var=False).pvalue))
    return ("One-way ANOVA", f"{k} groups, roughly symmetric values",
            float(stats.f_oneway(*parts).pvalue))


def run_category_test(table: pd.DataFrame) -> tuple[str, str, float | None, bool]:
    """table = counts (rows: groups, columns: values).
    Returns (test name, reason, p-value, small_expected_warning)."""
    table = table.loc[:, table.sum(axis=0) > 0]               # values nobody has
    if table.shape[1] < 2:
        return "-", "only one value is present, nothing to compare", None, False
    expected = stats.contingency.expected_freq(table.to_numpy())
    small = bool((expected < MIN_EXPECTED).any())
    if table.shape == (2, 2) and small:
        return ("Fisher's exact test", "2x2 table with an expected count below 5",
                float(stats.fisher_exact(table.to_numpy()).pvalue), False)
    chi2 = stats.chi2_contingency(table.to_numpy(), correction=False)
    reason = "counts per group (Pearson chi-square, no continuity correction)"
    return "Chi-square test", reason, float(chi2.pvalue), small


# ---------------------------------------------------------------------------
# 3. The tests table
# ---------------------------------------------------------------------------

def _diff_text(diff) -> str:
    return f"{_num(diff[0])} ({_num(diff[1])} to {_num(diff[2])})" if diff else "-"


def _smd_text(smd: float | None) -> str:
    if smd is None:
        return "-"
    return _num(abs(smd)) if abs(smd) < 0.01 else f"{abs(smd):.2f}"


def group_tests(df: pd.DataFrame, group_by: str, variable_types: dict | None = None,
                dictionary: dict | None = None, per_patient: bool = True) -> dict:
    """One row per variable (and per category value for the SMD). Returns a plain dict:

      {"columns": ["Characteristic", "Difference (95% CI)", "SMD", "Notable (SMD > 0.1)",
                   "Test", "p-value"],
       "rows": [...], "results": [{"variable": "eGFR", "test": "Welch t-test",
                                   "reason": "...", "p_value": 0.197, "smd": 0.15, ...}],
       "groups_compared": ["No", "Yes"], "notable": ["eGFR"], "notes": [...]}
    """
    types = resolve_types(df, variable_types)
    if group_by not in group_columns(df, variable_types):
        raise BaselineError(f"'{group_by}' cannot be used to compare groups. Choose a "
                            "category or yes/no column with a few values.")
    data, rule = one_row_per_patient(df, variable_types) if per_patient \
        else (df, "Every row is counted (not per patient).")
    names = sorted(data[group_by].dropna().unique(), key=str)
    groups = {str(v): data[data[group_by] == v] for v in names}

    # Groups with fewer than 2 patients cannot take part in a test
    used = {k: g for k, g in groups.items() if len(g) >= MIN_VALUES}
    left_out = [k for k in groups if k not in used]
    two = len(used) == 2
    first, second = (list(used)[0], list(used)[1]) if two else (None, None)
    diff_label = f"Difference {first} - {second} (95% CI)" if two else "Difference (95% CI)"
    columns = ["Characteristic", diff_label, "SMD", f"Notable (SMD > {SMD_LIMIT:g})",
               "Test", "p-value"]
    rows, results, notable = [], [], []

    def add(label, diff="", smd="", flag="", test="", p=""):
        rows.append(dict(zip(columns, [label, diff, smd, flag, test, p])))

    if len(used) < 2:
        return {"columns": columns, "rows": [], "results": [], "group_by": group_by,
                "groups_compared": list(used), "notable": [],
                "notes": [rule, "Fewer than 2 groups with 2 or more patients: nothing to test."]}

    # ---- numbers ----
    for col in [c for c in data.columns if types[c] in NUMBER_TYPES]:
        shape, _ = shape_of(data[col])
        parts = [g[col].dropna().astype(float) for g in used.values()]
        if any(len(p) < MIN_VALUES for p in parts):
            add(_label(col, dictionary), test="-", p="-")
            results.append({"variable": col, "test": None,
                            "reason": "a group has fewer than 2 values", "p_value": None})
            continue
        test, reason, p = run_number_test(parts, shape)
        smd = smd_means(parts[0], parts[1]) if two else None
        diff = None
        if two:
            diff = (bootstrap_difference_ci if shape == "skewed"
                    else welch_difference_ci)(parts[0], parts[1])
        flag = "Yes" if smd is not None and abs(smd) > SMD_LIMIT else ("No" if two else "")
        if flag == "Yes":
            notable.append(col)
        add(_label(col, dictionary), _diff_text(diff), _smd_text(smd), flag, test, format_p(p))
        results.append({"variable": col, "test": test, "reason": reason,
                        "p_value": None if p is None else round(p, 4),
                        "smd": None if smd is None else round(smd, 3),
                        "difference": None if diff is None else
                        {"estimate": float(_num(diff[0])), "ci_low": float(_num(diff[1])),
                         "ci_high": float(_num(diff[2]))}})

    # ---- categories: one test per variable, one SMD per value ----
    for col in [c for c in data.columns if types[c] in GROUP_TYPES and c != group_by]:
        counts = pd.DataFrame({k: g[col].value_counts() for k, g in used.items()}).T.fillna(0)
        counts = counts.reindex(columns=sorted(counts.columns, key=str))
        test, reason, p, small = run_category_test(counts)
        add(f"{_label(col, dictionary)}, %", test=test, p=format_p(p))
        level_smds = {}
        for level in counts.columns:
            diff = smd = None
            if two:
                n1, n2 = int(used[first][col].notna().sum()), int(used[second][col].notna().sum())
                x1, x2 = int(counts.loc[first, level]), int(counts.loc[second, level])
                if n1 and n2:
                    smd = smd_proportions(x1 / n1, x2 / n2)
                    diff = newcombe_difference_ci(x1, n1, x2, n2)
            flag = "Yes" if smd is not None and abs(smd) > SMD_LIMIT else ("No" if two else "")
            if flag == "Yes" and col not in notable:
                notable.append(col)
            level_smds[str(level)] = None if smd is None else round(smd, 3)
            add(f"    {level}", _diff_text(diff), _smd_text(smd), flag)
        results.append({"variable": col, "test": test if test != "-" else None,
                        "reason": reason, "p_value": None if p is None else round(p, 4),
                        "small_expected_counts": small, "smd_per_value": level_smds})

    notes = [rule,
             f"Groups compared: {', '.join(used)}."
             + (f" Left out of the tests (fewer than {MIN_VALUES} patients): "
                f"{', '.join(left_out)}." if left_out else ""),
             "SMD = standardised mean difference (size of the difference in standard "
             f"deviations; above {SMD_LIMIT:g} is notable). "
             + ("Shown as an absolute value." if two else "Only for 2 groups."),
             "Tests were chosen by a fixed rule: Welch t-test / one-way ANOVA for symmetric "
             "numbers, Mann-Whitney U / Kruskal-Wallis for skewed numbers, chi-square (or "
             "Fisher's exact test for a 2x2 table with an expected count below 5) for "
             "categories.",
             f"p < {P_LIMIT:g} means a difference this big would be unlikely if the groups were "
             "really the same. With many tests, some small p-values happen by chance; no "
             "correction for multiple testing was made. Exploratory only: differences are "
             "not adjusted for other variables and do not show cause and effect."]
    if any(r.get("small_expected_counts") for r in results):
        notes.append("Some category tests had expected counts below 5 in a table larger than "
                     "2x2, so their p-values may be unreliable.")
    return {"columns": columns, "rows": rows, "results": results, "group_by": group_by,
            "groups_compared": list(used), "notable": notable, "notes": notes}


def group_tests_as_dataframe(tests: dict, show_p_values: bool = True) -> pd.DataFrame:
    table = pd.DataFrame(tests["rows"], columns=tests["columns"])
    return table if show_p_values else table.drop(columns=["Test", "p-value"])
