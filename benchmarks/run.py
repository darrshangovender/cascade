"""Reproducible benchmark: the cascade against single-model baselines.

Compares, on a held-out test set:

  * cheap-only   : every query answered by the cheapest model (one call)
  * mid-only     : every query answered by the mid model (one call)
  * strong-only  : every query answered by the strongest model (one call)
  * cascade      : cheap -> mid -> strong. Thresholds calibrated on a separate
                   train set to reach 98% of strong-only accuracy at minimum cost
  * cascade-2tier: cheap -> strong (no mid tier), calibrated the same way. Added
                   when the price table was corrected to current list prices:
                   with mid and strong priced within 2x of each other, the mid
                   tier plus its self-check costs about as much as one strong call

Two providers:

    python benchmarks/run.py                       # default: offline MockLLM, no keys
    python benchmarks/run.py --provider anthropic  # real models, needs ANTHROPIC_API_KEY

The mock run is deterministic and is what the README reports. The Anthropic
run spends real money (a few hundred short calls with the defaults) and its
numbers depend on the models and the day; nothing in the README comes from it.
Every model call is cached in memory for the run, so the threshold sweep
replays answers instead of paying for them again.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

if __package__ in (None, ""):
    # Allow `python benchmarks/run.py` from the repo root.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.dataset import make_arithmetic_dataset, make_dataset  # noqa: E402
from cascade.calibration import CalibrationItem, calibrate, evaluate_thresholds  # noqa: E402
from cascade.cascade import Cascade, Tier  # noqa: E402
from cascade.grading import grade  # noqa: E402
from cascade.llm import LLM, MockLLM  # noqa: E402
from cascade.types import LLMResponse  # noqa: E402
from cascade.verifiers import ConsistencyVerifier, RuleVerifier, SelfCheckVerifier  # noqa: E402

MOCK_MODELS = ("gpt-4o-mini", "claude-sonnet-4-5", "claude-opus-4-7")
MOCK_SKILLS = (0.40, 0.65, 0.92)
ANTHROPIC_MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")


class CachedLLM:
    """Memoise completions by (system, prompt) and count the calls that were paid for."""

    def __init__(self, inner: LLM) -> None:
        self.inner = inner
        self.model = inner.model
        self.tier = inner.tier
        self._cache: dict[tuple[str | None, str], LLMResponse] = {}
        self.paid_calls = 0

    def complete(self, prompt: str, system: str | None = None) -> LLMResponse:
        key = (system, prompt)
        if key not in self._cache:
            self._cache[key] = self.inner.complete(prompt, system=system)
            self.paid_calls += 1
        return self._cache[key]


def build_models(provider: str, models: tuple[str, str, str]) -> list[LLM]:
    if provider == "mock":
        pairs = zip(models, MOCK_SKILLS, strict=True)
        return [MockLLM(m, i, skill=s) for i, (m, s) in enumerate(pairs)]
    if provider == "anthropic":
        from cascade.llm import AnthropicLLM

        return [CachedLLM(AnthropicLLM(m, i, max_tokens=512)) for i, m in enumerate(models)]
    raise ValueError(f"unknown provider {provider!r}")


def cascade_factory(models: list[LLM]) -> Callable:
    cheap, mid, strong = models

    def make(policy):
        return Cascade(
            [
                # Cheap tier: consistency over 5 samples. Cheap samples are
                # nearly free and agreement is a strong signal to stop early.
                Tier(cheap, ConsistencyVerifier(cheap, n=5, accept_threshold=0.6)),
                # Mid tier: one self-check call. Consistency here would cost
                # about five mid calls, roughly one strong call.
                Tier(mid, SelfCheckVerifier(mid)),
                Tier(strong, RuleVerifier()),  # last tier always accepts
            ],
            policy,
        )

    return make


def two_tier_factory(models: list[LLM]) -> Callable:
    cheap, _mid, strong = models

    def make(policy):
        return Cascade(
            [
                Tier(cheap, ConsistencyVerifier(cheap, n=5, accept_threshold=0.6)),
                Tier(strong, RuleVerifier()),
            ],
            policy,
        )

    return make


def _cascade_row(factory: Callable, n_tiers: int, train, test, target: float) -> dict:
    cal = calibrate(factory, train, n_tiers=n_tiers, target_accuracy=target)
    point = evaluate_thresholds(factory, test, cal.chosen.thresholds)
    return {
        "accuracy": round(point.accuracy, 4),
        "cost_per_q": round(point.mean_cost_usd, 6),
        "thresholds": [round(t, 2) for t in cal.chosen.thresholds],
        "met_target_on_train": cal.met_target,
        "tiers_per_q": round(point.mean_calls, 2),
        "verifier_calls_per_q": round(point.mean_verifier_calls, 2),
        "model_calls_per_q": round(point.mean_model_calls, 2),
    }


def single_model_baseline(items: list[CalibrationItem], model: LLM) -> dict:
    """True single-model baseline: one call per query, no verifier."""
    n_correct, total_cost = 0, 0.0
    for item in items:
        resp = model.complete(item.query.text)
        n_correct += grade(resp.text, item.gold)
        total_cost += resp.cost_usd
    n = len(items)
    return {
        "accuracy": round(n_correct / n, 4),
        "cost_per_q": round(total_cost / n, 6),
        "model_calls_per_q": 1.0,
    }


def run(provider: str, models: tuple[str, str, str], n_train: int, n_test: int) -> dict:
    if provider == "mock":
        train, test = make_dataset(n=n_train, seed=1), make_dataset(n=n_test, seed=2)
        dataset = "synthetic [GOLD] items, 60/25/15 easy/medium/hard difficulty mix"
    else:
        train = make_arithmetic_dataset(n=n_train, seed=1)
        test = make_arithmetic_dataset(n=n_test, seed=2)
        dataset = "synthetic seeded arithmetic word problems, gold computed in code"

    tier_models = build_models(provider, models)
    rows: dict[str, dict] = {
        "cheap-only": single_model_baseline(test, tier_models[0]),
        "mid-only": single_model_baseline(test, tier_models[1]),
        "strong-only": single_model_baseline(test, tier_models[2]),
    }

    target = rows["strong-only"]["accuracy"] * 0.98
    rows["cascade"] = _cascade_row(cascade_factory(tier_models), 3, train, test, target)
    rows["cascade-2tier"] = _cascade_row(two_tier_factory(tier_models), 2, train, test, target)

    strong = rows["strong-only"]

    def vs_strong(row: dict) -> dict:
        return {
            "cost_change_vs_strong": round(row["cost_per_q"] / strong["cost_per_q"] - 1, 4)
            if strong["cost_per_q"]
            else 0.0,
            "accuracy_ratio_vs_strong": round(row["accuracy"] / strong["accuracy"], 4)
            if strong["accuracy"]
            else 0.0,
        }

    for name in ("cascade", "cascade-2tier"):
        rows[name].update(vs_strong(rows[name]))

    result = {
        "provider": provider,
        "models": list(models),
        "dataset": dataset,
        "n_train": n_train,
        "n_test": n_test,
        "calibration_target_accuracy": round(target, 4),
        "rows": rows,
    }
    if provider != "mock":
        result["paid_calls"] = sum(m.paid_calls for m in tier_models)
    return result


def print_report(r: dict) -> None:
    print(f"\n=== cascade benchmark: {r['provider']} ({r['n_test']}-item test set) ===")
    print(f"dataset: {r['dataset']}; models: {', '.join(r['models'])}\n")
    print(f"{'strategy':14} {'accuracy':>9} {'cost/q (USD)':>13} {'model calls/q':>14}")
    for name, row in r["rows"].items():
        print(
            f"{name:14} {row['accuracy']:>9.1%} {row['cost_per_q']:>13.6f} "
            f"{row['model_calls_per_q']:>14.2f}"
        )
    for name in ("cascade", "cascade-2tier"):
        c = r["rows"][name]
        print(
            f"\n{name}: {c['accuracy_ratio_vs_strong']:.0%} of strong-only accuracy, "
            f"cost {c['cost_change_vs_strong']:+.0%} vs strong-only; thresholds {c['thresholds']}"
        )
        print(
            f"  per query: {c['tiers_per_q']} answer calls + {c['verifier_calls_per_q']} "
            f"verifier calls = {c['model_calls_per_q']} model calls"
        )
    if "paid_calls" in r:
        print(f"paid API calls this run: {r['paid_calls']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", choices=["mock", "anthropic"], default="mock")
    parser.add_argument(
        "--models", help="comma-separated cheap,mid,strong model ids (default per provider)"
    )
    parser.add_argument("--n-train", type=int, help="train items (mock 150, anthropic 30)")
    parser.add_argument("--n-test", type=int, help="test items (mock 200, anthropic 40)")
    parser.add_argument("--out", help="results path (default benchmarks/results[-provider].json)")
    args = parser.parse_args(argv)

    if args.provider == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
        print("--provider anthropic needs ANTHROPIC_API_KEY (and `pip install -e .[anthropic]`).")
        return 2

    default_models = MOCK_MODELS if args.provider == "mock" else ANTHROPIC_MODELS
    models = tuple(args.models.split(",")) if args.models else default_models
    if len(models) != 3:
        parser.error("--models needs exactly three ids: cheap,mid,strong")
    n_train = args.n_train or (150 if args.provider == "mock" else 30)
    n_test = args.n_test or (200 if args.provider == "mock" else 40)

    result = run(args.provider, models, n_train, n_test)
    print_report(result)

    suffix = "" if args.provider == "mock" else f"-{args.provider}"
    out = Path(args.out) if args.out else Path(__file__).parent / f"results{suffix}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
