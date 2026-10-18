"""The benchmark harness itself: call accounting and the optional real-provider path."""

import pytest

from benchmarks.accounting_ablation import legacy_grade, measure
from benchmarks.dataset import make_arithmetic_dataset
from benchmarks.run import CachedLLM, main, run
from cascade.grading import grade, numbers_in
from cascade.llm import MockLLM, price_of
from cascade.types import LLMResponse


def test_mock_run_reports_every_model_call():
    """The README used to quote "1.69 model calls per query"; that figure counted
    tiers attempted and left out every verifier call (4 consistency samples on
    the cheap tier alone)."""
    r = run("mock", ("gpt-4o-mini", "claude-sonnet-4-5", "claude-opus-4-7"), 20, 20)
    c = r["rows"]["cascade"]
    assert c["model_calls_per_q"] == pytest.approx(c["tiers_per_q"] + c["verifier_calls_per_q"])
    # Every query enters at the cheap tier, which runs 4 extra consistency samples.
    assert c["verifier_calls_per_q"] >= 4.0
    assert "cascade-2tier" in r["rows"]


def test_cached_llm_pays_once_per_distinct_prompt():
    inner = MockLLM("gpt-4o-mini", 0, 0.5)
    cached = CachedLLM(inner)
    a = cached.complete("q [GOLD:7||0.2]")
    b = cached.complete("q [GOLD:7||0.2]")
    cached.complete("q [GOLD:7||0.2]", system="other")
    assert a is b
    assert cached.paid_calls == 2


def test_arithmetic_dataset_golds_are_computed_and_gradeable():
    items = make_arithmetic_dataset(n=25, seed=3)
    assert len(items) == 25
    for item in items:
        assert "[GOLD" not in item.query.text  # real models must not see the answer
        assert item.gold.lstrip("-").isdigit()
        assert grade(f"The answer is {item.gold}.", item.gold)


def test_anthropic_provider_refuses_to_run_without_a_key(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert main(["--provider", "anthropic"]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().out


def test_real_provider_path_runs_end_to_end_with_a_fake_client(monkeypatch):
    """Exercise the anthropic code path offline by swapping the SDK wrapper for a
    deterministic fake that answers arithmetic correctly on the strong tier only."""
    import cascade.llm as llm_mod

    class FakeAnthropic:
        def __init__(self, model, tier, max_tokens=512):
            self.model, self.tier = model, tier

        def complete(self, prompt, system=None):
            text = "VERDICT: NO, CONFIDENCE: 30" if system else ("1" if self.tier < 2 else "?")
            return LLMResponse(text, self.model, self.tier, 10, 2, 0.001 * (self.tier + 1))

    monkeypatch.setattr(llm_mod, "AnthropicLLM", FakeAnthropic)
    r = run("anthropic", ("a", "b", "c"), 5, 5)
    assert r["paid_calls"] > 0
    assert set(r["rows"]) == {"cheap-only", "mid-only", "strong-only", "cascade", "cascade-2tier"}


def test_unknown_model_price_warns():
    with pytest.warns(UserWarning, match="no price for model"):
        price_of("some-unlisted-model-x", 1000, 1000)


def test_arithmetic_golds_agree_with_the_question_text():
    """Regression: the stockpile template said "holds {a} tonnes" but its gold was
    computed from a * 100, so every stockpile item had a wrong gold and a correct
    model would have been graded wrong. Re-derive each gold from the numbers printed
    in the question."""
    solvers = {
        "multiplied by": lambda n: n[0] * n[1],
        "crates": lambda n: n[0] * n[1] * n[2],
        "haul truck": lambda n: n[0] * n[1] * n[2],
        "stockpile": lambda n: n[0] - n[1] * n[2],
        "conveyor": lambda n: n[0] * (n[1] - n[2]),
    }
    seen = set()
    for item in make_arithmetic_dataset(n=200, seed=7):
        text = item.query.text
        key = next(k for k in solvers if k in text)
        seen.add(key)
        assert float(item.gold) == solvers[key](numbers_in(text)), text
    assert seen == set(solvers)


def test_legacy_grader_is_the_substring_rule_the_ablation_reproduces():
    assert legacy_grade("42", "4")  # the bug
    assert not grade("42", "4")


def test_ablation_isolates_the_price_correction():
    """Same set, grader and calibration: only the Opus price differs between the two
    runs, so accuracy is identical and the cost ratio moves against the cascade."""
    old = measure(legacy_grader=False, legacy_prices=True, n_train=40, n_test=40)
    new = measure(legacy_grader=False, legacy_prices=False, n_train=40, n_test=40)
    assert old["accuracy_vs_strong"] == new["accuracy_vs_strong"]
    assert old["strong_only_cost_per_q"] > new["strong_only_cost_per_q"]
    assert old["cost_vs_strong"] < new["cost_vs_strong"]
