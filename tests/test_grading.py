"""Regression tests for the shared grader (cascade/grading.py).

The old grader was bidirectional substring containment, so gold "4" graded
answer "42" correct and a truncated "Par" graded correct against "Paris".
"""

import pytest

from cascade.calibration import _grade
from cascade.grading import final_number, grade, numbers_in
from cascade.llm import _plausible_wrong


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        ("42", "4"),  # the headline bug: "4" in "42"
        ("4", "42"),  # and the reverse direction
        ("14", "4"),
        ("400", "40"),
        ("-3", "3"),
        ("Par", "Paris"),  # truncated text used to pass via `a in g`
        ("Parish", "Paris"),  # no whole-token match
        ("", "42"),
        ("no idea", "42"),
    ],
)
def test_wrong_answers_grade_wrong(answer, gold):
    assert not grade(answer, gold)


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        ("42", "42"),
        ("The answer is 42.", "42"),
        ("Answer: 42", "42"),
        ("42.0", "42"),
        ("1,234", "1234"),
        ("$1,200", "1200"),
        ("R36", "36"),
        ("42", "42 degrees"),
        ("Paris", "paris"),
        ("Paris, France", "Paris"),
        ("They meet at 17:17", "17:17"),
    ],
)
def test_right_answers_grade_right(answer, gold):
    assert grade(answer, gold)


def test_final_number_prefers_the_answer_marker():
    # "3 crates of 5" would grade 5 by last-number; the marker says 15.
    assert final_number("3 crates of 5 each, so the answer is 15 boxes") == 15
    assert final_number("2 + 2 = 4") == 4
    assert final_number("no digits here") is None


def test_numbers_in_handles_currency_and_thousands():
    assert numbers_in("R45,000 and $1,250.50") == [45000, 1250.5]


def test_calibration_grade_is_the_shared_grader():
    assert _grade("42", "4") is False
    assert _grade("4", "4") is True


def test_mock_wrong_numeric_answers_never_grade_correct():
    for gold in range(0, 1000):
        for seed in (1, 2):
            assert not grade(_plausible_wrong(str(gold), seed), str(gold)), (gold, seed)


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        ("R47 880", "47880"),  # South African grouping
        ("R47" + chr(0xA0) + "880", "47880"),
        ("1 000 000", "1000000"),
        (".5", "0.5"),
        ("-.5", "-0.5"),
    ],
)
def test_space_grouped_and_leading_dot_numbers_grade_correct(answer, gold):
    assert grade(answer, gold)


@pytest.mark.parametrize(
    ("answer", "gold"),
    [("47 8800", "47880"), ("47 880", "880"), (".5", "5"), ("12 345", "345")],
)
def test_grouping_does_not_make_wrong_answers_pass(answer, gold):
    assert not grade(answer, gold)


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        ("1000000001", "1000000000"),  # a float tolerance called these equal
        ("0.1000000001", "0.1"),
        ("0", "0.0000000001"),
        ("12345678901234567890", "12345678901234567891"),
        (chr(0x2212) + "5", "5"),  # unicode minus is a minus, not nothing
        ("5", chr(0x2212) + "5"),
    ],
)
def test_near_misses_and_signs_do_not_grade_correct(answer, gold):
    assert not grade(answer, gold)


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        (chr(0x2212) + "5", "-5"),
        (chr(0x2013) + "5", "-5"),
        ("1e5", "100000"),
        ("42.0", "42"),
        ("42.000", "42"),
        ("12345678901234567890", "12345678901234567890"),
    ],
)
def test_signs_exponents_and_exact_big_numbers_grade_correct(answer, gold):
    assert grade(answer, gold)
