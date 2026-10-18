"""Answer grading shared by calibration, the benchmarks and the mock grader.

Calibration picks thresholds by measuring accuracy, so the grader is part of
the optimiser: a lenient grader makes cheap tiers look better than they are
and the calibrator then under-escalates.

Rules
-----
* Empty answers or golds never grade correct.
* **Numeric gold** (the gold contains exactly one number, optionally with a
  unit or currency, e.g. ``"42"``, ``"42 degrees"``, ``"$1,200"``): the answer
  is correct only if its *final answer number* equals the gold value. The final
  answer number is the first number after the last ``answer:`` / ``answer is``
  marker if there is one, otherwise the last number in the text. ``"42"`` does
  not match gold ``"4"``, and ``"4"`` does not match gold ``"42"``.
* **Text gold**: after lowercasing, whitespace collapsing and trimming edge
  punctuation, the answer must equal the gold or contain it as a whole-token
  phrase. ``"Paris, France"`` matches ``"paris"``; ``"Parish"`` and ``"Par"``
  do not.

The previous grader used substring containment in both directions, so
gold ``"4"`` vs answer ``"42"`` (and ``"Par"`` vs ``"Paris"``) graded correct.
"""

from __future__ import annotations

import re
from decimal import Decimal

# Currency markers that may sit directly in front of a number: $5, R36, €3.
_CURRENCY_RE = re.compile(r"(?:(?<![A-Za-z])R(?=\s?\d)|[$€£¥])")
# A number: optional sign, digits with optional thousands groups (commas, or spaces in the
# South African style "R47 880"), optional decimals (".5" counts). Not preceded by a
# letter/digit/dot (so "x2" and "v1.2.3" parts are skipped) and not followed by another digit.
# The no-break and narrow no-break spaces are spelled with chr() to keep the source ASCII-clean.
_GROUP_SPACE = " " + chr(0xA0) + chr(0x202F)
_NUMBER_RE = re.compile(
    r"(?<![\w.])-?(?:(?:\d{1,3}(?:,\d{3})+|\d{1,3}(?:[" + _GROUP_SPACE + r"]\d{3})+(?!\d)|\d+)"
    r"(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d{1,2})?(?!\d)"
)
# The unicode minus sign and the en dash, read as "-" (code points, to keep the source ASCII).
_MINUS_FOLD = {0x2212: "-", 0x2013: "-"}
_GROUPING_RE = re.compile("[," + _GROUP_SPACE + "]")
_ANSWER_MARKER_RE = re.compile(r"answer\s*(?:is|:|=)", re.IGNORECASE)
_EDGE_PUNCT = " \t\n.,;:!?\"'()[]{}"


def numbers_in(text: str) -> list[Decimal]:
    """Every number in ``text``, in order, with currency and thousands separators removed.

    Values are exact ``Decimal`` s, so ``1000000001`` and ``1000000000`` are different numbers
    (a float tolerance would call them equal).
    """
    cleaned = _CURRENCY_RE.sub("", text.translate(_MINUS_FOLD))
    return [Decimal(_GROUPING_RE.sub("", m.group(0))) for m in _NUMBER_RE.finditer(cleaned)]


def canonical_number(value: Decimal) -> str:
    """Text form of a number with no trailing zeros: ``Decimal("42.0")`` -> ``"42"``."""
    if value == 0:
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def final_number(text: str) -> Decimal | None:
    """The number a free-text answer commits to, or ``None`` if it has none."""
    markers = list(_ANSWER_MARKER_RE.finditer(text))
    if markers:
        after = numbers_in(text[markers[-1].end() :])
        if after:
            return after[0]
    nums = numbers_in(text)
    return nums[-1] if nums else None


def normalise_text(text: str) -> str:
    """Lowercase, collapse whitespace, trim surrounding punctuation."""
    return " ".join(text.lower().split()).strip(_EDGE_PUNCT)


def grade(answer: str, gold: str) -> bool:
    """Return True when ``answer`` is a correct answer for ``gold``."""
    if not answer or not answer.strip() or not gold or not gold.strip():
        return False

    gold_numbers = numbers_in(gold)
    if len(gold_numbers) == 1:
        got = final_number(answer)
        if got is None:
            return False
        want = gold_numbers[0]
        return got == want

    a, g = normalise_text(answer), normalise_text(gold)
    if not a or not g:
        return False
    if a == g:
        return True
    return re.search(rf"(?<!\w){re.escape(g)}(?!\w)", a) is not None
