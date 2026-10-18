from cascade.budget import Budget
from cascade.cascade import Cascade, Tier
from cascade.llm import MockLLM
from cascade.policy import AlwaysAcceptPolicy, ThresholdPolicy
from cascade.types import Query
from cascade.verifiers import RuleVerifier
from tests.conftest import gold_query


def test_always_accept_stops_at_entry_tier(three_tiers):
    casc = Cascade(three_tiers, AlwaysAcceptPolicy())
    result = casc.run(gold_query("What is 2+2?", "4", 0.1))
    assert len(result.steps) == 1
    assert result.final_tier == 0


def test_high_threshold_forces_escalation(three_tiers):
    # Threshold 0.99 at tiers 0 and 1 → almost always escalate to the top tier.
    casc = Cascade(three_tiers, ThresholdPolicy([0.99, 0.99, 0.0]))
    result = casc.run(gold_query("Prove a hard theorem", "QED", 0.9))
    assert result.final_tier == 2
    assert len(result.steps) == 3


def test_min_tier_hint_respected(three_tiers):
    casc = Cascade(three_tiers, AlwaysAcceptPolicy())
    q = Query("easy [GOLD:4||0.1]", min_tier=1)
    result = casc.run(q, entry_tier=0)
    assert result.steps[0].tier == 1  # min_tier overrides entry


def test_budget_stops_escalation():
    # Two tiers, tiny budget that only affords one call.
    tiers = [
        Tier(MockLLM("gpt-4o-mini", 0, 0.3), RuleVerifier()),
        Tier(MockLLM("claude-opus-4-7", 1, 0.9), RuleVerifier()),
    ]
    casc = Cascade(tiers, ThresholdPolicy([0.99, 0.0]))
    budget = Budget(max_calls=1)
    result = casc.run(gold_query("q", "a", 0.5), budget=budget)
    # Only one model call fit inside the budget.
    assert len(result.steps) == 1


def test_result_accounting(three_tiers):
    casc = Cascade(three_tiers, ThresholdPolicy([0.99, 0.99, 0.0]))
    result = casc.run(gold_query("hard", "x", 0.9))
    # Total cost includes both the model responses AND the verifier LLM calls.
    expected = sum(s.response.cost_usd + s.verdict.cost_usd for s in result.steps)
    assert result.total_cost_usd == expected
    assert result.total_cost_usd > 0
    assert result.n_escalations >= 1


def test_verifier_cost_is_charged(three_tiers):
    # The self-check + judge verifiers spend tokens; total must exceed the bare
    # model-response cost.
    casc = Cascade(three_tiers, ThresholdPolicy([0.99, 0.99, 0.0]))
    result = casc.run(gold_query("hard", "x", 0.9))
    response_only = sum(s.response.cost_usd for s in result.steps)
    assert result.total_cost_usd > response_only


def test_empty_cascade_raises():
    import pytest

    with pytest.raises(ValueError):
        Cascade([], AlwaysAcceptPolicy())


def test_budget_breach_before_any_tier_raises_not_crashes():
    """A budget too small for even one call left `steps` empty, and the
    exhaustion path did `steps[-1]` — an IndexError instead of a decision.
    There is no 'best answer so far' here, so the breach must surface."""
    from cascade.budget import BudgetExceeded

    tiers = [Tier(MockLLM("gpt-4o-mini", 0, 0.3), RuleVerifier())]
    casc = Cascade(tiers, ThresholdPolicy([0.0]))
    with pytest.raises(BudgetExceeded):
        casc.run(gold_query("q", "a", 0.5), budget=Budget(max_calls=0))


import pytest  # noqa: E402  (kept beside the test that needs it)


def test_route_latency_includes_verifier_calls():
    """Verifier calls run one after another with the answer, so they cost wall-clock time.
    Route latency used to count the answer calls only."""
    from cascade.verifiers import ConsistencyVerifier

    m = MockLLM("gpt-4o-mini", 0, 0.99, latency_ms=50.0)
    casc = Cascade([Tier(m, ConsistencyVerifier(m, n=5))], AlwaysAcceptPolicy())
    result = casc.run(gold_query("q", "7", 0.05))
    assert result.steps[0].verdict.latency_ms == 200.0  # four extra samples at 50 ms
    assert result.total_latency_ms == 250.0  # plus the answer itself


def test_a_latency_cap_counts_verifier_time():
    """The answer alone (50 ms) is inside a 120 ms cap; the four sequential verifier samples
    (200 ms) are what push the route over it, so escalation stops after tier 0."""
    from cascade.verifiers import ConsistencyVerifier

    cheap = MockLLM("gpt-4o-mini", 0, 0.99, latency_ms=50.0)
    strong = MockLLM("claude-opus-4-7", 1, 0.99, latency_ms=50.0)
    tiers = [Tier(cheap, ConsistencyVerifier(cheap, n=5)), Tier(strong, RuleVerifier())]
    casc = Cascade(tiers, ThresholdPolicy([1.01, 0.0]))
    result = casc.run(gold_query("q", "7", 0.05), budget=Budget(max_latency_ms=120))
    assert [s.tier for s in result.steps] == [0]
    assert result.total_latency_ms == 250.0


def test_a_verifier_that_tips_the_cap_still_returns_its_verified_answer():
    """The answer fit the budget; its verifier's calls tipped it over. The step used to be
    thrown away and route() raised, although a verified answer existed."""
    from cascade.verifiers import ConsistencyVerifier

    m = MockLLM("gpt-4o-mini", 0, 0.99)
    q = gold_query("q", "7", 0.05)
    one_call = m.complete(q.text).cost_usd
    casc = Cascade([Tier(m, ConsistencyVerifier(m, n=5))], AlwaysAcceptPolicy())
    result = casc.run(q, budget=Budget(max_cost_usd=one_call * 1.5))
    assert result.answer == "7" and len(result.steps) == 1
    assert result.total_cost_usd > one_call * 1.5  # the verifier's spend is reported, not hidden


def test_an_overspent_route_stops_escalating_and_returns_the_best_step():
    from cascade.verifiers import ConsistencyVerifier

    cheap = MockLLM("gpt-4o-mini", 0, 0.99)
    strong = MockLLM("claude-opus-4-7", 1, 0.99)
    q = gold_query("q", "7", 0.05)
    one_call = cheap.complete(q.text).cost_usd
    tiers = [Tier(cheap, ConsistencyVerifier(cheap, n=5)), Tier(strong, RuleVerifier())]
    casc = Cascade(tiers, ThresholdPolicy([1.01, 0.0]))  # tier 0 can never be accepted
    result = casc.run(q, budget=Budget(max_cost_usd=one_call * 1.5))
    assert [s.tier for s in result.steps] == [0]  # the budget stopped the escalation
    assert result.final_tier == 0


def test_the_cost_of_a_call_that_breached_the_cap_is_reported():
    """The strong tier's call ran and was paid for, so total_cost_usd must include it even
    though its (unverified) answer is not returned."""
    cheap = MockLLM("gpt-4o-mini", 0, 0.3)
    strong = MockLLM("claude-opus-4-7", 1, 0.9)
    q = gold_query("q", "7", 0.5)
    cheap_cost = cheap.complete(q.text).cost_usd
    strong_cost = strong.complete(q.text).cost_usd
    tiers = [Tier(cheap, RuleVerifier()), Tier(strong, RuleVerifier())]
    casc = Cascade(tiers, ThresholdPolicy([1.01, 0.0]))
    result = casc.run(q, budget=Budget(max_cost_usd=cheap_cost * 1.5))
    assert result.final_tier == 0 and len(result.steps) == 1
    assert result.total_cost_usd == pytest.approx(cheap_cost + strong_cost)
