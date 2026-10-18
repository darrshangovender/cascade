import pytest

from cascade.llm import MockLLM
from cascade.types import LLMResponse, Query, Verdict
from cascade.verifiers import (
    ConsistencyVerifier,
    JudgeVerifier,
    RuleVerifier,
    SelfCheckVerifier,
)
from cascade.verifiers.consistency import _norm


def _resp(text: str, tier: int = 0) -> LLMResponse:
    return LLMResponse(text, "m", tier, 10, 5, 0.0)


def test_rule_verifier_rejects_empty():
    v = RuleVerifier(min_len=1)
    verdict = v.verify(Query("q"), _resp("   "))
    assert not verdict.passed
    assert verdict.verifier == "rules"


def test_rule_verifier_rejects_refusal():
    v = RuleVerifier()
    verdict = v.verify(Query("q"), _resp("I cannot help with that."))
    assert not verdict.passed


def test_rule_verifier_pattern():
    v = RuleVerifier(pattern=r"^\d+$")
    assert v.verify(Query("q"), _resp("42")).passed
    assert not v.verify(Query("q"), _resp("forty-two")).passed


def test_rule_verifier_predicate():
    v = RuleVerifier(predicate=lambda q, a: a.startswith("YES"))
    assert v.verify(Query("q"), _resp("YES it is")).passed
    assert not v.verify(Query("q"), _resp("NO")).passed


def test_verdict_confidence_bounds():
    import pytest

    with pytest.raises(ValueError):
        Verdict(True, 1.5)


def test_self_check_returns_verdict():
    model = MockLLM("gpt-4o-mini", tier=0, skill=0.5)
    v = SelfCheckVerifier(model)
    verdict = v.verify(Query("What is 2+2? [GOLD:4||0.1]"), _resp("4"))
    assert isinstance(verdict, Verdict)
    assert verdict.verifier == "self_check"


def test_consistency_needs_min_two():
    import pytest

    model = MockLLM("gpt-4o-mini", tier=0, skill=0.5)
    with pytest.raises(ValueError):
        ConsistencyVerifier(model, n=1)


def test_consistency_agreement_is_confidence():
    model = MockLLM("gpt-4o-mini", tier=0, skill=0.99)  # near-perfect → consistent
    v = ConsistencyVerifier(model, n=5)
    q = Query("What is 2+2? [GOLD:4||0.05]")
    verdict = v.verify(q, _resp("4"))
    assert 0.0 <= verdict.confidence <= 1.0


def test_judge_scores():
    judge = MockLLM("claude-opus-4-7", tier=2, skill=0.95)
    v = JudgeVerifier(judge)
    verdict = v.verify(Query("What is 2+2? [GOLD:4||0.05]"), _resp("4"))
    assert verdict.verifier == "judge"


def test_consistency_confidence_tracks_the_candidate_not_the_mode():
    """A candidate the samples contradict must not inherit the modal answer's
    agreement. It used to: 1-of-5 support reported confidence 0.8, and the
    cascade picks its winner by confidence."""

    class _Fixed:
        model, tier = "m", 0

        def __init__(self, text: str) -> None:
            self.text = text

        def complete(self, prompt: str, system: str | None = None) -> LLMResponse:
            return LLMResponse(self.text, "m", 0, 10, 5, 0.0)

    v = ConsistencyVerifier(_Fixed("8"), n=5)
    verdict = v.verify(Query("q"), _resp("7"))
    assert not verdict.passed
    assert verdict.confidence == 0.2   # 1 of 5 samples backs "7", not 4 of 5


def test_consistency_confidence_unchanged_when_candidate_is_modal():
    class _Fixed:
        model, tier = "m", 0

        def complete(self, prompt: str, system: str | None = None) -> LLMResponse:
            return LLMResponse("7", "m", 0, 10, 5, 0.0)

    v = ConsistencyVerifier(_Fixed(), n=5)
    verdict = v.verify(Query("q"), _resp("7"))
    assert verdict.passed
    assert verdict.confidence == 1.0


def test_verifiers_report_their_own_model_calls():
    """Verifier calls are model calls; the benchmark reports them separately."""
    from tests.conftest import gold_query

    m = MockLLM("gpt-4o-mini", 0, 0.5)
    q = gold_query("What is 2+2?", "4", 0.1)
    resp = m.complete(q.text)
    assert ConsistencyVerifier(m, n=5).verify(q, resp).model_calls == 4
    assert SelfCheckVerifier(m).verify(q, resp).model_calls == 1
    assert JudgeVerifier(m).verify(q, resp).model_calls == 1
    assert RuleVerifier().verify(q, resp).model_calls == 0


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("1,234", "1234"),
        ("$1,234.00", "1234"),
        ("The answer is 15 boxes", "15"),
        ("3 crates of 5 each, so the answer is 15", "15.0"),
        ("  Paris. ", "paris"),
    ],
)
def test_consistency_votes_equivalent_answers_together(a, b):
    assert _norm(a) == _norm(b)


@pytest.mark.parametrize(("a", "b"), [("1,234", "1,235"), ("12", "13"), ("Paris", "Parish")])
def test_consistency_keeps_different_answers_apart(a, b):
    """Regression: the old normaliser took the first digit run, so "1,234" and
    "1,235" both became "1" and counted as full agreement."""
    assert _norm(a) != _norm(b)


def test_consistency_norm_survives_absurdly_long_numbers():
    assert _norm("9" * 400)  # float overflow to inf must not raise


def test_consistency_votes_exponent_and_unicode_minus_forms_together():
    assert _norm("1e5") == _norm("100000") == "100000"
    assert _norm(chr(0x2212) + "5") == _norm("-5") == "-5"
