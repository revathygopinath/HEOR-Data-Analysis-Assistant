"""Tests for Part B Step 5: comparing groups with 95% confidence intervals.

Two kinds of checks:
  1. HAND-CHECKED numbers (worked out on paper, shown in the comments).
  2. The SAME numbers from SciPy's own functions, a second, independent way.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tools.baseline_table import BaselineError
from tools.group_comparison import (BOOT_METHOD, T_METHOD, WILSON_METHOD, compare_groups,
                                    comparison_as_dataframe, mean_ci_bootstrap, mean_ci_t,
                                    proportion_ci_wilson, shape_of)

# ---- 1. The t-interval for a mean ----

def test_t_interval_by_hand():
    # 40, 50, 60: mean 50, SD 10, SE = 10 / sqrt(3) = 5.774
    # t for 95% with 2 degrees of freedom = 4.303 -> half-width 4.303 x 5.774 = 24.84
    low, high = mean_ci_t(pd.Series([40, 50, 60]))
    assert round(low, 2) == 25.16 and round(high, 2) == 74.84


def test_t_interval_matches_scipy():
    values = pd.Series([62.0, 55.5, 71.2, 48.9, 66.3, 59.0, 70.1])
    expected = stats.t.interval(0.95, len(values) - 1, loc=values.mean(),
                                scale=stats.sem(values))
    assert mean_ci_t(values) == pytest.approx(expected)


def test_t_interval_needs_two_values():
    assert mean_ci_t(pd.Series([50.0])) is None
    assert mean_ci_t(pd.Series([50.0, None])) is None      # empty cells are left out


# ---- 2. The Wilson interval for a percentage ----

def test_wilson_by_hand():
    # 8 of 10: the textbook Wilson interval is 49.0% to 94.3%
    low, high = proportion_ci_wilson(8, 10)
    assert round(low, 1) == 49.0 and round(high, 1) == 94.3


def test_wilson_never_goes_below_0_or_above_100():
    assert proportion_ci_wilson(0, 10) == pytest.approx((0.0, 27.75), abs=0.01)
    low, high = proportion_ci_wilson(10, 10)
    assert high == pytest.approx(100.0) and round(low, 2) == 72.25


@pytest.mark.parametrize("count,total", [(1, 3), (17, 40), (150, 300), (299, 300)])
def test_wilson_matches_scipy(count, total):
    ci = stats.binomtest(count, total).proportion_ci(confidence_level=0.95, method="wilson")
    assert proportion_ci_wilson(count, total) == pytest.approx((100 * ci.low, 100 * ci.high))


def test_wilson_with_no_patients():
    assert proportion_ci_wilson(0, 0) is None


# ---- 3. Skewed numbers: the bootstrap ----

SKEWED = pd.Series([100, 120, 130, 150, 160, 200, 250, 400, 900, 3000], dtype=float)  # costs


def test_shape_rule():
    assert shape_of(SKEWED)[0] == "skewed"                       # one very high value
    assert shape_of(pd.Series([40, 50, 60, 55, 45]))[0] == "symmetric"
    assert shape_of(pd.Series([1, 2]))[0] == "symmetric"         # too few to judge


def test_bootstrap_gives_the_same_answer_every_time():
    assert mean_ci_bootstrap(SKEWED) == mean_ci_bootstrap(SKEWED)       # fixed seed


def test_bootstrap_is_close_to_scipy():
    # SciPy draws its own random samples, so the ends differ a little, not a lot
    ours = mean_ci_bootstrap(SKEWED)
    settings = dict(n_resamples=2000, method="percentile")
    try:                                    # SciPy 1.15 and newer call the random source "rng"
        result = stats.bootstrap((SKEWED.to_numpy(),), np.mean,
                                 rng=np.random.default_rng(1), **settings)
    except TypeError:                       # older SciPy calls it "random_state"
        result = stats.bootstrap((SKEWED.to_numpy(),), np.mean,
                                 random_state=np.random.default_rng(1), **settings)
    theirs = result.confidence_interval
    assert ours[0] == pytest.approx(theirs.low, rel=0.15)
    assert ours[1] == pytest.approx(theirs.high, rel=0.15)
    assert ours[0] < SKEWED.mean() < ours[1]


def test_bootstrap_of_identical_values_is_that_value():
    assert mean_ci_bootstrap(pd.Series([7.0, 7.0, 7.0])) == (7.0, 7.0)


# ---- 4. The comparison table ----
# 6 rows, 4 patients (same table as test_baseline_table.py).
# Baseline: P1 (52, Male, Yes), P2 (60, Female, No), P3 (70, Female, No), P4 (80, Male, No)

TYPES = {"patient_id": "id", "visit_date": "date", "age": "numerical",
         "sex": "categorical", "diabetes": "binary"}


@pytest.fixture
def df():
    return pd.DataFrame({
        "patient_id": ["P1", "P1", "P2", "P3", "P4", "P4"],
        "visit_date": ["2021-03-01", "2021-01-01", "2021-02-01", "2021-02-01",
                       "2021-05-01", "2021-06-01"],
        "age": [50, 52, 60, 70, 80, 81],
        "sex": ["Male", "Male", "Female", "Female", "Male", "Male"],
        "diabetes": ["Yes", "Yes", "No", "No", "No", "No"],
    })


def cell(comparison, label, column_start):
    column = next(c for c in comparison["columns"] if c.startswith(column_start))
    row = next(r for r in comparison["rows"] if r["Characteristic"].strip() == label)
    return row[column]


def test_table_layout_and_patient_counts(df):
    c = compare_groups(df, "diabetes", TYPES)
    assert c["columns"] == ["Characteristic", "Method", "Overall (N=4)",
                            "diabetes: No (N=3)", "diabetes: Yes (N=1)"]


def test_mean_with_ci_per_group(df):
    c = compare_groups(df, "diabetes", TYPES)
    # No group = 60, 70, 80: mean 70, SD 10 -> 70 +/- 24.84 = 45.2 to 94.8
    assert cell(c, "Mean (95% CI)", "diabetes: No") == "70.0 (45.2 to 94.8)"
    assert cell(c, "Mean (95% CI)", "diabetes: Yes") == "52.0 (-)"       # 1 patient: no CI
    row = next(r for r in c["rows"] if r["Characteristic"].strip() == "Mean (95% CI)")
    assert row["Method"] == T_METHOD


def test_percent_with_wilson_ci(df):
    c = compare_groups(df, "diabetes", TYPES)
    # Female in the No group: 2 of 3 = 66.7%; Wilson 20.8% to 93.9%
    assert cell(c, "Female", "diabetes: No") == "66.7% (20.8 to 93.9)"
    result = next(r for r in c["results"] if r.get("level") == "Female")
    assert result["method"] == WILSON_METHOD
    assert result["groups"]["No"] == {"n": 3, "count": 2, "estimate": 66.7,
                                      "ci_low": 20.8, "ci_high": 93.9}


def test_skewed_column_uses_bootstrap_for_every_group():
    data = pd.DataFrame({"arm": ["A", "B"] * 5, "cost": SKEWED})
    c = compare_groups(data, "arm", {"arm": "categorical", "cost": "numerical"})
    result = c["results"][0]
    assert result["shape"] == "skewed" and result["method"] == BOOT_METHOD


def test_bad_group_column_is_refused(df):
    with pytest.raises(BaselineError):
        compare_groups(df, "age", TYPES)


def test_small_group_note_and_data_unchanged(df):
    before = df.copy()
    c = compare_groups(df, "diabetes", TYPES)
    assert any("Small group(s)" in n and "No, Yes" in n for n in c["notes"])
    pd.testing.assert_frame_equal(df, before)


def test_as_dataframe(df):
    out = comparison_as_dataframe(compare_groups(df, "sex", TYPES))
    assert list(out.columns) == ["Characteristic", "Method", "Overall (N=4)",
                                 "sex: Female (N=2)", "sex: Male (N=2)"]


def test_demo_file_matches_scipy():
    data = pd.read_csv("data/synthetic_ckd_patients.csv")
    c = compare_groups(data, "diabetes")
    age = next(r for r in c["results"] if r["variable"] == "age")["groups"]["Yes"]
    first = data.drop_duplicates("patient_id")
    values = first.loc[first["diabetes"] == "Yes", "age"]
    low, high = stats.t.interval(0.95, len(values) - 1, loc=values.mean(),
                                 scale=stats.sem(values))
    assert (age["ci_low"], age["ci_high"]) == (round(low, 1), round(high, 1))
