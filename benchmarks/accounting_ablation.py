"""What inflated the first published cascade headline?

The first version of this repo reported "94% of strong-only accuracy at 34% lower
cost, 1.69 model calls per query". Three things about that measurement were wrong.
This script re-creates the original behaviour and corrects them cumulatively, on
the same synthetic set, calibration procedure and seeds as ``benchmarks/run.py``,
so each correction's effect can be read off:

  1. grader   the original grader treated an answer as correct when either string
              contained the other ("4" in "42"). Corrected: exact numeric match /
              whole-token text match (``cascade.grading``).
  2. prices   the original price table priced ``claude-opus-4-7`` at the retired
              Opus 4 / 4.1 rate ($15 / $75 per million tokens). Corrected to the
              $5 / $25 list price on Anthropic's pricing page (checked 2026-10-14).
  3. calls    "1.69 model calls per query" counted answer calls only. Every route
              also runs verifier calls (four consistency samples on the cheap tier,
              a self-check on the mid tier); ``model_calls_per_q`` counts all of
              them. This changes the reported figure, not the cost: verifier cost
              was already charged to each route.

    python benchmarks/accounting_ablation.py

Offline and deterministic (MockLLM). Writes ``benchmarks/ablation.json``.
"""

from __future__ import annotations

import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import benchmarks.run as bench  # noqa: E402
import cascade.llm as llm  # noqa: E402

LEGACY_OPUS_PRICE = (0.015, 0.075)  # USD per 1k tokens: the retired Opus 4 / 4.1 rate


def legacy_grade(answer: str, gold: str) -> bool:
    """The original rule: correct if either string contains the other."""
    a, g = answer.strip().lower(), gold.strip().lower()
    if not a or not g:
        return False
    return g in a or a in g


def measure(
    *, legacy_grader: bool, legacy_prices: bool, n_train: int = 150, n_test: int = 200
) -> dict:
    with ExitStack() as stack:
        if legacy_grader:
            for target in (
                "benchmarks.run.grade",
                "cascade.calibration.grade",
                "cascade.llm.grade",
            ):
                stack.enter_context(mock.patch(target, legacy_grade))
        if legacy_prices:
            stack.enter_context(mock.patch.dict(llm.PRICES, {"claude-opus-4-7": LEGACY_OPUS_PRICE}))
        r = bench.run("mock", bench.MOCK_MODELS, n_train, n_test)
    c = r["rows"]["cascade"]
    return {
        "accuracy_vs_strong": c["accuracy_ratio_vs_strong"],
        "cost_vs_strong": c["cost_change_vs_strong"],
        "answer_calls_per_q": c["tiers_per_q"],
        "model_calls_per_q": c["model_calls_per_q"],
        "strong_only_cost_per_q": r["rows"]["strong-only"]["cost_per_q"],
        "cascade_cost_per_q": c["cost_per_q"],
    }


STEPS = (
    ("original accounting", {"legacy_grader": True, "legacy_prices": True}),
    ("+ strict grader", {"legacy_grader": False, "legacy_prices": True}),
    ("+ current Opus price", {"legacy_grader": False, "legacy_prices": False}),
)


def main() -> int:
    rows = {name: measure(**flags) for name, flags in STEPS}
    print("3-tier cascade (cheap -> mid -> strong), MockLLM, synthetic set; cumulative\n")
    header = (
        f"{'step':22} {'acc vs strong':>13} {'cost vs strong':>15} "
        f"{'answer calls/q':>15} {'all model calls/q':>18}"
    )
    print(header)
    for name, m in rows.items():
        print(
            f"{name:22} {m['accuracy_vs_strong']:>13.1%} {m['cost_vs_strong']:>+15.1%} "
            f"{m['answer_calls_per_q']:>15.2f} {m['model_calls_per_q']:>18.2f}"
        )
    out = Path(__file__).parent / "ablation.json"
    out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
