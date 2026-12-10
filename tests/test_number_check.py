"""Tests for the 'invented number' safety check."""

from agent.number_check import find_unverified_numbers

TOOL_RESULT = {"eGFR": {"n": 288, "missing": 15, "mean": 55.0, "median": 56.6,
                        "q1": 41.18, "q3": 69.03, "min": 5.0, "max": 107.0}}


def test_copied_numbers_are_fine_even_when_rounded():
    answer = "n = 288, mean 55.0, median 56.6, Q1 41.2, Q3 69.0, range 5.0 to 107."
    assert find_unverified_numbers(answer, [TOOL_RESULT]) == []


def test_number_calculated_by_the_ai_is_caught():
    # 69.03 - 41.18 = 27.85: the AI did maths itself. This happened in a real test run.
    answer = "Q1 = 41.2, Q3 = 69.0 (IQR = 27.8)."
    assert find_unverified_numbers(answer, [TOOL_RESULT]) == ["27.8"]


def test_category_names_like_G3b_are_not_numbers():
    assert find_unverified_numbers("Most patients are in stage G3b.", [TOOL_RESULT]) == []


def test_numbers_from_the_question_are_allowed():
    assert find_unverified_numbers("Patients over 65 ...", [], question="age over 65") == []


def test_unit_glued_to_a_number_is_caught():
    # Found in a real report: "55.0 mL/min/1.73m²" - the AI added units with no space.
    assert find_unverified_numbers("eGFR 55.0 mL/min/1.73m²", [TOOL_RESULT]) == ["1.73"]


def test_normal_rounding_is_allowed():
    # Python said 14.65; the AI wrote 14.7. That is honest rounding, not invention.
    assert find_unverified_numbers("SD 14.7", [{"sd": 14.65}]) == []
    assert find_unverified_numbers("SD 14.8", [{"sd": 14.65}]) == ["14.8"]


def test_special_minus_signs_are_read_as_minus():
    # Part B Step 7: the AI wrote "\u20112.5" (non-breaking hyphen); the tool said -2.5
    tool = [{"difference": "1.6 (-2.5 to 5.7)", "other": "-0.6 (-2.2 to 0.4)"}]
    answer = "difference 1.6, CI \u20112.5 to 5.7; HbA1c \u22120.6 (\u20112.2 to 0.4)"
    assert find_unverified_numbers(answer, tool) == []


def test_range_dash_is_not_a_minus():
    tool = [{"smd": [0.076, 0.157]}]
    assert find_unverified_numbers("SMDs range 0.076\u20130.157", tool) == []


def test_wrong_sign_is_still_caught():
    assert find_unverified_numbers("a change of \u20112.5", [{"x": 2.5}]) == ["-2.5"]
