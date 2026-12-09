"""Tests for Part B Step 6: statistical tests, SMD and the difference between groups.

Each method is checked in two ways:
  1. a number worked out by hand or taken from a published paper, and
  2. the same number from SciPy's own function (a second, independent way).
"""

import pandas as pd
import pytest
from scipy import stats

from tools.baseline_table import BaselineError
from tools.group_tests import (bootstrap_difference_ci, format_p, group_tests,
                               newcombe_difference_ci, run_category_test, run_number_test,
                               smd_means, smd_proportions, group_tests_as_dataframe,
                               welch_difference_ci)

# ---- 1. SMD ----

def test_smd_for_means_by_hand():
    # A: 40, 50, 60 (mean 50, SD 10). B: 50, 60, 70 (mean 60, SD 10)
    # SMD = (50 - 60) / sqrt((100 + 100) / 2) = -10 / 10 = -1.0
    assert smd_means(pd.Series([40, 50, 60]), pd.Series([50, 60, 70])) == -1.0


def test_smd_for_proportions_by_hand():
    # 50% vs 30%: (0.5 - 0.3) / sqrt((0.25 + 0.21) / 2) = 0.2 / 0.4796 = 0.417
    assert smd_proportions(0.5, 0.3) == pytest.approx(0.417, abs=0.001)
    assert smd_proportions(0.0, 0.0) == 0.0                      # nobody has it in either


def test_smd_needs_two_values_per_group():
    assert smd_means(pd.Series([1.0]), pd.Series([1.0, 2.0])) is None


# ---- 2. Difference with a 95% CI ----

def test_welch_difference_matches_scipy():
    a = pd.Series([10, 12, 14, 16, 18.0])
    b = pd.Series([11, 13, 13, 20, 25, 30.0])
    diff, low, high = welch_difference_ci(a, b)
    ci = stats.ttest_ind(a, b, equal_var=False).confidence_interval()
    assert diff == pytest.approx(-4.667, abs=0.001)
    assert (low, high) == pytest.approx((ci.low, ci.high))


def test_newcombe_matches_the_published_example():
    # Newcombe (1998), Statistics in Medicine 17:873, Table II: 56/70 vs 48/80,
    # method 10 gives +0.0524 to +0.3339
    diff, low, high = newcombe_difference_ci(56, 70, 48, 80)
    assert diff == pytest.approx(20.0)
    assert (round(low, 2), round(high, 2)) == (5.24, 33.39)


def test_newcombe_second_published_example():
    # Same paper: 9/10 vs 3/10 -> +0.1705 to +0.8090
    _, low, high = newcombe_difference_ci(9, 10, 3, 10)
    assert (round(low, 2), round(high, 2)) == (17.05, 80.90)


def test_bootstrap_difference_is_repeatable_and_sensible():
    a = pd.Series([100, 120, 130, 150, 900.0])
    b = pd.Series([90, 100, 110, 120, 130.0])
    first = bootstrap_difference_ci(a, b)
    assert first == bootstrap_difference_ci(a, b)           # fixed seed
    assert first[1] < first[0] < first[2]


# ---- 3. The rule table picks the test ----

A = pd.Series([1.0, 2, 3, 4, 5])
B = pd.Series([2.0, 3, 4, 5, 9])
C = pd.Series([0.0, 1, 1, 2, 3])


def test_two_symmetric_groups_use_welch():
    name, _, p = run_number_test([A, B], "symmetric")
    assert name == "Welch t-test"
    assert p == pytest.approx(stats.ttest_ind(A, B, equal_var=False).pvalue)


def test_three_symmetric_groups_use_anova():
    name, _, p = run_number_test([A, B, C], "symmetric")
    assert name == "One-way ANOVA" and p == pytest.approx(stats.f_oneway(A, B, C).pvalue)


def test_skewed_groups_use_rank_tests():
    assert run_number_test([A, B], "skewed")[0] == "Mann-Whitney U"
    assert run_number_test([A, B, C], "skewed")[0] == "Kruskal-Wallis"


def test_category_test_chi_square_by_hand():
    # 2x2: 30/20 vs 20/30. Expected = 25 in every cell.
    # chi2 = 4 x (5^2 / 25) = 4.0, 1 degree of freedom -> p = 0.0455
    table = pd.DataFrame({"Yes": [30, 20], "No": [20, 30]}, index=["A", "B"])
    name, _, p, small = run_category_test(table)
    assert name == "Chi-square test" and not small
    assert p == pytest.approx(0.0455, abs=0.0001)


def test_small_2x2_table_uses_fisher():
    table = pd.DataFrame({"Yes": [3, 0], "No": [2, 5]}, index=["A", "B"])
    name, _, p, _ = run_category_test(table)
    assert name == "Fisher's exact test"
    assert p == pytest.approx(stats.fisher_exact([[3, 2], [0, 5]]).pvalue)


def test_only_one_value_cannot_be_tested():
    table = pd.DataFrame({"Yes": [3, 4]}, index=["A", "B"])
    assert run_category_test(table)[0] == "-"


def test_format_p():
    assert format_p(0.0004) == "<0.001" and format_p(0.04567) == "0.046"
    assert format_p(None) == "-"


# ---- 4. The whole table ----
# 20 patients: group A (10) ages 40-49 and 80% female;
#              group B (10) ages 60-69 and 20% female  -> clearly different

@pytest.fixture
def df():
    return pd.DataFrame({
        "arm": ["A"] * 10 + ["B"] * 10,
        "age": list(range(40, 50)) + list(range(60, 70)),
        "sex": ["F"] * 8 + ["M"] * 2 + ["F"] * 2 + ["M"] * 8,
    })


TYPES = {"arm": "categorical", "age": "numerical", "sex": "categorical"}


def row(tests, label):
    return next(r for r in tests["rows"] if r["Characteristic"].strip() == label)


def test_clear_differences_are_found(df):
    t = group_tests(df, "arm", TYPES)
    age = row(t, "age")
    # Means 44.5 vs 64.5, both SD 3.03 -> difference -20.0, SMD 20 / 3.03 = 6.61
    assert age["Difference A - B (95% CI)"].startswith("-20.0 (")
    assert age["SMD"] == "6.61" and age["Notable (SMD > 0.1)"] == "Yes"
    assert age["Test"] == "Welch t-test" and age["p-value"] == "<0.001"
    # F: 80% vs 20% -> difference +60.0 points
    assert row(t, "F")["Difference A - B (95% CI)"].startswith("60.0 (")
    assert t["notable"] == ["age", "sex"]


def test_p_values_can_be_hidden(df):
    t = group_tests(df, "arm", TYPES)
    assert "p-value" in group_tests_as_dataframe(t).columns
    assert "p-value" not in group_tests_as_dataframe(t, show_p_values=False).columns


def test_groups_with_one_patient_are_left_out_of_tests(df):
    df.loc[20] = ["C", 55, "F"]                            # group C: only 1 patient
    t = group_tests(df, "arm", TYPES)
    assert t["groups_compared"] == ["A", "B"]
    assert "Left out of the tests (fewer than 2 patients): C." in t["notes"][1]


def test_three_groups_have_no_smd(df):
    extra = pd.DataFrame({"arm": ["C"] * 3, "age": [55, 56, 57], "sex": ["F", "M", "F"]})
    t = group_tests(pd.concat([df, extra], ignore_index=True), "arm", TYPES)
    assert row(t, "age")["Test"] == "One-way ANOVA" and row(t, "age")["SMD"] == "-"


def test_bad_group_column_is_refused(df):
    with pytest.raises(BaselineError):
        group_tests(df, "age", TYPES)


def test_demo_file_against_scipy():
    data = pd.read_csv("data/synthetic_ckd_patients.csv").drop_duplicates("patient_id")
    t = group_tests(pd.read_csv("data/synthetic_ckd_patients.csv"), "diabetes")
    egfr = next(r for r in t["results"] if r["variable"] == "eGFR")
    no = data.loc[data["diabetes"] == "No", "eGFR"].dropna()
    yes = data.loc[data["diabetes"] == "Yes", "eGFR"].dropna()
    assert egfr["test"] == "Welch t-test"
    assert egfr["p_value"] == round(stats.ttest_ind(no, yes, equal_var=False).pvalue, 4)
