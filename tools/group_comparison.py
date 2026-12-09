"""Part B Step 5: compare groups, with 95% confidence intervals (CIs).

Table 1 says "the mean age in the diabetes group is 64.6". But that is from a
SAMPLE of patients. With other patients it would be a bit different. A 95%
confidence interval shows that uncertainty: "64.6 (61.2 to 68.0)" means the true
mean is very likely somewhere between 61.2 and 68.0. Narrow = precise, wide = uncertain.
Two groups whose intervals hardly overlap are probably really different
(Step 6 adds the formal tests and the SMD).

The methods follow the rule table in the Part B plan, written here once:

  Variable                        Summary   95% CI method
  number, roughly symmetric       mean      t-distribution: mean +/- t x SD / sqrt(n)
  number, skewed (|skew| > 1)     mean      bootstrap: 2,000 resamples, percentile, fixed seed
  category / yes-no               %         Wilson score interval

Why different methods? The t-interval assumes the values are roughly symmetric.
Costs or length of stay usually have a long right tail (a few very high values),
so for them we use the bootstrap, which makes no such assumption.
Why Wilson for %? The simple "p +/- 1.96 x SE" interval behaves badly for small
groups or % near 0 or 100 (it can even go below 0%). Wilson stays between 0 and 100.

Same patients as Table 1 (one row per patient). Like every file in tools/:
plain Python, no Streamlit, no AI. The data is not changed.
"""

import math

import numpy as np
import pandas as pd
from scipy import stats

from tools.baseline_table import BaselineError, _label, _num, group_columns, one_row_per_patient
from tools.variable_types import GROUP_TYPES, NUMBER_TYPES, columns_of_type, resolve_types

CONFIDENCE = 0.95
SKEW_LIMIT = 1.0              # |skewness| above this -> "skewed" -> bootstrap CI
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 2026         # fixed, so the same data always gives the same interval
Z = stats.norm.ppf(0.5 + CONFIDENCE / 2)      # 1.959964..., used by Wilson

T_METHOD = "t-distribution"
BOOT_METHOD = (f"bootstrap ({BOOTSTRAP_RESAMPLES:,} resamples, percentile, "
               f"seed {BOOTSTRAP_SEED})")
WILSON_METHOD = "Wilson score interval"


# ---------------------------------------------------------------------------
# 1. The three CI methods (each small, so each can be tested on its own)
# ---------------------------------------------------------------------------

def mean_ci_t(values: pd.Series) -> tuple[float, float] | None:
    """mean +/- t(0.975, n-1) x SD / sqrt(n). None if fewer than 2 values."""
    v = values.dropna().astype(float)
    n = len(v)
    if n < 2:
        return None
    half = stats.t.ppf(0.5 + CONFIDENCE / 2, n - 1) * v.std() / math.sqrt(n)
    return float(v.mean() - half), float(v.mean() + half)


def mean_ci_bootstrap(values: pd.Series) -> tuple[float, float] | None:
    """Percentile bootstrap: draw n values WITH replacement, 2,000 times, take the
    mean each time; the CI is the middle 95% of those 2,000 means."""
    v = values.dropna().astype(float).to_numpy()
    if len(v) < 2:
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = rng.choice(v, size=(BOOTSTRAP_RESAMPLES, len(v)), replace=True).mean(axis=1)
    alpha = (1 - CONFIDENCE) / 2
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def proportion_ci_wilson(count: int, total: int) -> tuple[float, float] | None:
    """Wilson score interval for count / total, as PERCENTAGES (0 to 100)."""
    if total == 0:
        return None
    p = count / total
    denominator = 1 + Z ** 2 / total
    centre = (p + Z ** 2 / (2 * total)) / denominator
    half = Z * math.sqrt(p * (1 - p) / total + Z ** 2 / (4 * total ** 2)) / denominator
    return float(100 * max(0.0, centre - half)), float(100 * min(1.0, centre + half))


def shape_of(values: pd.Series) -> tuple[str, float | None]:
    """'symmetric' or 'skewed', and the skewness. Fewer than 3 values -> symmetric."""
    v = values.dropna().astype(float)
    if len(v) < 3 or v.nunique() < 2:
        return "symmetric", None
    skew = float(v.skew())                # pandas: adjusted Fisher-Pearson skewness
    return ("skewed" if abs(skew) > SKEW_LIMIT else "symmetric"), round(skew, 2)


# ---------------------------------------------------------------------------
# 2. The comparison table
# ---------------------------------------------------------------------------

def _ci_text(ci: tuple[float, float] | None) -> str:
    # "to", not "-": a dash would be confusing with negative numbers (-2.0 - -1.0)
    return f"({_num(ci[0])} to {_num(ci[1])})" if ci else "(-)"


def compare_groups(df: pd.DataFrame, group_by: str, variable_types: dict | None = None,
                   dictionary: dict | None = None, per_patient: bool = True) -> dict:
    """Each variable, per group, with a 95% CI. Returns a plain dict:

      {"columns": ["Characteristic", "Method", "Overall (N=60)", "sex: Female (N=32)", ...],
       "rows": [{"Characteristic": "age", "Method": "", ...},                 # heading
                {"Characteristic": "    Mean (95% CI)", "Method": "t-distribution",
                 "Overall (N=60)": "62.2 (59.1 to 65.3)", ...}, ...],
       "results": [{"variable": "age", "kind": "mean", "method": "...", "skewness": -0.3,
                    "groups": {"Overall": {"n": 60, "estimate": 62.2, "ci_low": 59.1,
                                           "ci_high": 65.3}, "Female": {...}}}, ...],
       "notes": [...]}
    """
    types = resolve_types(df, variable_types)
    if group_by not in group_columns(df, variable_types):
        raise BaselineError(f"'{group_by}' cannot be used to compare groups. Choose a "
                            "category or yes/no column with a few values.")

    data, rule = one_row_per_patient(df, variable_types) if per_patient \
        else (df, "Every row is counted (not per patient).")
    groups = [("Overall", data)] + [
        (str(v), data[data[group_by] == v])
        for v in sorted(data[group_by].dropna().unique(), key=str)]
    headers = [f"Overall (N={len(data)})"] + [f"{group_by}: {name} (N={len(part)})"
                                              for name, part in groups[1:]]

    rows, results = [], []

    def add(label: str, method: str, cells: list) -> None:
        rows.append({"Characteristic": label, "Method": method, **dict(zip(headers, cells))})

    # ---- numbers: mean with a t or bootstrap CI ----
    for col in [c for c in data.columns if types[c] in NUMBER_TYPES]:
        # The shape is judged on ALL patients, so every group uses the SAME method
        # (otherwise two groups of one variable could get different methods).
        shape, skew = shape_of(data[col])
        method = BOOT_METHOD if shape == "skewed" else T_METHOD
        ci_function = mean_ci_bootstrap if shape == "skewed" else mean_ci_t
        add(_label(col, dictionary), "", [""] * len(groups))
        cells, by_group = [], {}
        for name, part in groups:
            v = part[col].dropna()
            if v.empty:
                cells.append("-")
                by_group[name] = {"n": 0, "estimate": None, "ci_low": None, "ci_high": None}
                continue
            ci = ci_function(v)
            cells.append(f"{_num(v.mean())} {_ci_text(ci)}")
            by_group[name] = {"n": int(len(v)), "estimate": float(_num(v.mean())),
                              "ci_low": float(_num(ci[0])) if ci else None,
                              "ci_high": float(_num(ci[1])) if ci else None}
        add("    Mean (95% CI)", method, cells)
        results.append({"variable": col, "kind": "mean", "method": method,
                        "shape": shape, "skewness": skew, "groups": by_group})

    # ---- categories: % with a Wilson CI ----
    for col in [c for c in data.columns if types[c] in GROUP_TYPES and c != group_by]:
        add(f"{_label(col, dictionary)}, % (95% CI)", "", [""] * len(groups))
        for level in sorted(data[col].dropna().unique(), key=str):
            cells, by_group = [], {}
            for name, part in groups:
                total = int(part[col].notna().sum())
                count = int((part[col] == level).sum())
                ci = proportion_ci_wilson(count, total)
                cells.append(f"{_num(100 * count / total)}% {_ci_text(ci)}" if total else "-")
                by_group[name] = {"n": total, "count": count,
                                  "estimate": float(_num(100 * count / total)) if total else None,
                                  "ci_low": float(_num(ci[0])) if ci else None,
                                  "ci_high": float(_num(ci[1])) if ci else None}
            add(f"    {level}", WILSON_METHOD, cells)
            results.append({"variable": col, "level": str(level), "kind": "percent",
                            "method": WILSON_METHOD, "groups": by_group})

    notes = [rule,
             "95% confidence intervals (CI) in brackets. Numbers: mean, with a t-distribution "
             f"CI, or a bootstrap CI when the values are skewed (|skewness| > {SKEW_LIMIT:g}). "
             "Categories: % of patients with a value, with a Wilson score CI.",
             "A CI shows how precise an estimate is. It is not a test: formal tests and the "
             "standardised mean difference (SMD) are in tools/group_tests.py. Exploratory only."]
    n_no_group = int(data[group_by].isna().sum())
    if n_no_group:
        notes.append(f"{n_no_group} patient(s) with no {group_by} value are only in the "
                     "Overall column.")
    small = [name for name, part in groups[1:] if len(part) < 10]
    if small:
        notes.append(f"Small group(s) (fewer than 10 patients): {', '.join(small)}. "
                     "Their intervals are wide and should be read with care.")

    return {"columns": ["Characteristic", "Method"] + headers, "rows": rows,
            "results": results, "group_by": group_by, "n_patients": int(len(data)),
            "notes": notes}


def comparison_as_dataframe(comparison: dict) -> pd.DataFrame:
    return pd.DataFrame(comparison["rows"], columns=comparison["columns"])
