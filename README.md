<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/header-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/header-light.svg">
  <img src="docs/assets/header-light.svg" alt="cascade. Route each LLM call to the cheapest model that will get it right. Motif: a query is verified at the cheap tier, fails, and climbs a ladder of tiers until the verifier accepts it." width="100%">
</picture>

# cascade — route each LLM call to the cheapest model that will get it right

[![tests](https://github.com/darrshangovender/cascade/actions/workflows/tests.yml/badge.svg)](https://github.com/darrshangovender/cascade/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://python.org)
[![Anthropic](https://img.shields.io/badge/Anthropic-Claude-CC785C)](https://anthropic.com)

> A verifier-gated model cascade: answer with the cheapest model first, verify the answer, escalate only when verification fails, and fit the escalation thresholds offline to a target accuracy at minimum cost.

## Why this exists

The default way to use LLMs is to pick one model and send it everything. Most queries are easy and a small model answers them; a minority need a frontier model. A cascade spends the expensive model only where it earns its cost — but only if two things hold: the verifier can tell when the cheap answer is wrong, and the price gap between tiers is wide enough to pay for the verification. This repo makes both measurable, offline, before you route real traffic.

**One of four on inference economics:** `cascade` (route to the cheapest model) · [thinking-loop](https://github.com/darrshangovender/thinking-loop) (spend more when it's hard) · [context-compress](https://github.com/darrshangovender/context-compress) (shrink the input) · [guardrail](https://github.com/darrshangovender/guardrail) (validate both ends).

## Quick start

```bash
pip install -e ".[dev]"            # zero runtime dependencies
python examples/quickstart.py      # three queries through a 3-tier cascade, offline
python benchmarks/run.py           # the Results table below, offline
python benchmarks/accounting_ablation.py   # how the first published headline was corrected
```

```python
from cascade import Router, Tier, ThresholdPolicy
from cascade.llm import MockLLM                 # swap for AnthropicLLM / OpenAILLM
from cascade.verifiers import ConsistencyVerifier, SelfCheckVerifier, RuleVerifier

cheap  = MockLLM("gpt-4o-mini",       tier=0, skill=0.40)
mid    = MockLLM("claude-sonnet-4-5", tier=1, skill=0.65)
strong = MockLLM("claude-opus-4-7",   tier=2, skill=0.92)

router = Router(
    tiers=[
        Tier(cheap,  ConsistencyVerifier(cheap, n=5)),  # 4 extra cheap calls
        Tier(mid,    SelfCheckVerifier(mid)),           # 1 extra mid call
        Tier(strong, RuleVerifier()),                   # top tier: always accept
    ],
    policy=ThresholdPolicy([0.7, 0.6, 0.0]),            # calibrate these
)

# MockLLM reads the gold answer and difficulty from the [GOLD:answer||difficulty] tag; a real
# model (AnthropicLLM / OpenAILLM) would just be given the question.
result = router.route("What is the capital of France? [GOLD:Paris||0.1]")
print(result.answer, result.final_tier, result.total_cost_usd, result.n_model_calls)
```

## How it works

```mermaid
flowchart LR
    Q[query] --> D{difficulty?}
    D -->|easy| T0
    D -->|hard| T1
    T0[cheap model] --> V0{verify}
    V0 -->|confident| A0[return]
    V0 -->|unsure| T1[mid model]
    T1 --> V1{verify}
    V1 -->|confident| A1[return]
    V1 -->|unsure| T2[strong model]
    T2 --> A2[return]
```

1. **Estimate difficulty** to pick the entry tier — easy starts cheap, hard skips a doomed cheap call.
2. **Answer at the current tier**, then **verify** into a `Verdict(passed, confidence)`.
3. **The policy decides**: `passed and confidence ≥ threshold` accepts and returns (the last tier always accepts); otherwise escalate.
4. **The budget charges every model and verifier call** for cost and latency. `max_calls` bounds answer calls only; verifier calls are spend, not generation calls.
5. On budget exhaustion, return the highest-confidence step seen. A call that already ran counts towards `total_cost_usd` even if its answer breached the cap. If no tier completed (the first answer itself breaches a cap), raise `BudgetExceeded` rather than return an empty answer.
6. Return a `RouteResult` with the answer, the winning tier, the step trace, end-to-end cost and `n_model_calls` (answers plus verifier calls).

| Verifier | Extra calls | Signal | Use on |
|---|---|---|---|
| `RuleVerifier` | 0 | Structural: non-empty, no refusal marker, regex/predicate | pre-filter; top tier |
| `SelfCheckVerifier` | 1 | Model grades its own answer | mid tiers |
| `ConsistencyVerifier` | N−1 | Agreement across N samples | cheap tiers |
| `JudgeVerifier` | 1 (stronger model) | A stronger model scores 0–10 | penultimate tier |

`calibration.calibrate()` sweeps a threshold grid, simulates the cascade over a labelled set for each vector, keeps the accuracy/cost Pareto frontier, and returns the cheapest point that meets the target ([docs/calibration.md](docs/calibration.md)).

## Results

Produced by `python benchmarks/run.py` (writes `benchmarks/results.json`; `python benchmarks/plot_frontier.py` redraws [the chart](.github/assets/frontier.svg)). Measured on a **synthetic** set — 150 train / 200 test items, seeds 1 and 2 — answered by the deterministic `MockLLM`, with costs from the list prices in `cascade/llm.py`. Thresholds are calibrated on train to reach 98% of strong-only accuracy, then evaluated on test.

![Accuracy against cost per query for the five strategies](.github/assets/frontier.svg)

| strategy | accuracy | cost / query | model calls / query | vs strong-only |
|---|---|---|---|---|
| cheap-only (`gpt-4o-mini` prices) | 61.0% | $0.000003 | 1.00 | — |
| mid-only (`claude-sonnet-4-5` prices) | 80.0% | $0.000070 | 1.00 | — |
| strong-only (`claude-opus-4-7` prices) | 93.5% | $0.000117 | 1.00 | baseline |
| cascade, 3 tiers (cheap → mid → strong) | 88.0% | $0.000176 | 6.14 | 94% of accuracy, **+50% cost** |
| cascade, 2 tiers (cheap → strong) | 93.0% | $0.000111 | 5.79 | 99% of accuracy, −5% cost |

"Model calls" counts everything: the 3-tier cascade makes 1.69 answer calls per query plus 4.46 verifier calls (four consistency samples on the cheap tier for every query, a self-check on the mid tier). The 2-tier cascade makes 1.79 answer calls plus 4.0 verifier calls.

**What this shows.** At current list prices the mid tier does not pay for itself: Opus 4.7 costs about 1.7× Sonnet 4.5 per token, so a Sonnet answer plus its self-check costs slightly more than one Opus call (2 x $0.000070 against $0.000117, from the table), and the 3-tier cascade ends up dearer than calling the strong model directly. Dropping the mid tier gives 93.0% against 93.5% for strong-only (a gap well inside the ~2-point sampling noise noted under Limitations) at 5% lower cost. The general lesson the harness makes measurable: a cascade saves money only when the escalation target is many times dearer than the tiers below it *including their verifiers*. Run the calibrator with your own models and prices before assuming a saving.

**What this does not show.** `MockLLM` draws correctness from a logistic function of `skill − difficulty` (skills 0.40 / 0.65 / 0.92, a 60/25/15 easy/medium/hard mix) and estimates tokens at four characters each. The numbers characterise the mechanism, not your traffic and not the real models whose prices are borrowed. A real-model run is available (below) but has not been run for this README.

### Correction to the first published headline

Version 0.1.0 of this README reported "94% of the strongest model's accuracy at 34% lower cost, 1.69 model calls per query". On the same synthetic set and calibration procedure, `python benchmarks/accounting_ablation.py` re-creates that figure and applies the corrections one at a time:

| accounting | accuracy vs strong-only | cost vs strong-only | answer calls / query | all model calls / query |
|---|---|---|---|---|
| 0.1.0: substring grader, Opus 4.7 priced at $15 / $75 per M tokens | 94.1% | −34.2% | 1.69 | 6.14 |
| + strict grader | 94.1% | −34.2% | 1.69 | 6.14 |
| + Opus 4.7 at its $5 / $25 list price (current) | 94.1% | **+50.4%** | 1.69 | 6.14 |

The price table is what flipped the sign: the strong tier was overstated 3x, so avoiding it looked like a saving. The grader fix changes nothing on this mock set, because `MockLLM`'s wrong answers are the gold plus or minus one and never contain it; it matters on real model output, where gold `"4"` used to accept `"42"`. "1.69 model calls" counted answer calls only; the verifiers add 4.46 more per query.

### Optional: real-model benchmark (needs a key)

```bash
pip install -e ".[anthropic]"
export ANTHROPIC_API_KEY=...
python benchmarks/run.py --provider anthropic            # claude-haiku-5-5 / sonnet-5-5 / opus-5-5
python benchmarks/run.py --provider anthropic --models claude-haiku-4-5,claude-sonnet-4-5,claude-opus-4-7
```

This uses 30 train / 40 test synthetic arithmetic word problems whose golds are computed in code (`make_arithmetic_dataset`), real API calls, and an in-memory cache so the threshold sweep replays answers instead of paying for them again. A route makes at most eight distinct calls per item (three answers, four consistency samples, one self-check), so the defaults cap at 560 paid calls; the run prints the actual number. It writes `benchmarks/results-anthropic.json`. It spends real money, its results vary by model version and day, and it has not been run for anything in this README. Any model id missing from `cascade/llm.py`'s price table warns and uses a placeholder price, so add the price first.

## Design decisions

| Decision | Why |
|---|---|
| **Verifier calls are charged to the budget and counted as model calls** | A consistency check at n=5 is five model calls. Accounting that ignored it would make the calibrator pick cost-blind thresholds and the headline understate call volume. |
| **Strict grading** | Numeric golds must equal the answer's final number; text golds must match as a whole-token phrase. A lenient grader makes the cheap tier look better than it is, and the calibrator then under-escalates. |
| **Offline deterministic `MockLLM`** | Tests and the benchmark run with zero API keys, so anyone can reproduce the repo. The mock role-plays both answerer and grader. |
| **Difficulty sets the entry tier, not the answer** | Cheap to compute, and being wrong only costs one extra escalation. The verifiers are the safety net. |
| **Pareto frontier, not a single point** | "Best" depends on your accuracy target. The optimiser returns the whole curve and the cheapest point that clears your bar. |
| **Unknown model prices warn** | `price_of` falls back to a placeholder price for unlisted models and emits a `UserWarning`, because every calibration decision depends on the price table. |
| **Provider clients lazily imported** | `import cascade` never requires the Anthropic or OpenAI SDK. |

## Limitations

- **The benchmark is synthetic.** See Results; the mock's accuracy model and four-characters-per-token estimate decide every number in the table.
- **`ConsistencyVerifier` degenerates to whole-string equality on prose.** Numeric answers vote by their final number (the grader's convention), but anything without a number is compared as a whole normalised string, so on free-form answers agreement collapses and the verifier always escalates. An answer that mixes words with a number votes as that number: `"Alice, 12"` and `"Bob, 12"` agree.
- **The benchmark set is small.** At 200 test items the binomial standard error on each accuracy is about 2 points (`sqrt(p(1-p)/n)`), so differences of a point or two between rows are not meaningful. The run is deterministic, but a different seed would move the rows by about that much.
- **The grader follows the "final number" convention.** A hedged answer such as `"3 or 4"` grades against its last number, and a text answer that negates the gold (`"not Paris"`) still contains it as a token. Digit groups separated by one space (`5 100`) read as one number (5100), because that is how South African amounts are written. Fine for short, single-answer tasks; use a judge for open-ended ones.
- **Calibration is brute-force grid search.** Three tiers on the default six-point grid is 36 full simulations; five tiers is 1,296. The Pareto filter is O(n²).
- **`HeuristicDifficulty` is uncalibrated constants with substring cue matching.** "how many" fires on "how many days until my order ships", and one cue hit dominates the score. The benchmark enters every query at tier 0, so the difficulty router has unit tests but no measured effect in this README.
- **Provider errors are not handled by the cascade.** The SDKs retry transient errors (two retries by default), but an error that survives them propagates out of `route()` rather than triggering escalation or a budget-aware fallback.
- **Prices are a hand-maintained table** (Anthropic rates checked against the pricing page on 2026-10-14; OpenAI's against third-party trackers only). Stale prices silently skew calibration toward the wrong tier.

## Project layout

```
cascade/
├── cascade/
│   ├── llm.py              # provider clients, deterministic MockLLM, price table
│   ├── grading.py          # numeric / whole-token answer grading
│   ├── difficulty.py       # heuristic + LLM difficulty estimators
│   ├── cascade.py          # the tier-by-tier executor
│   ├── router.py           # entry point: difficulty → cascade
│   ├── policy.py           # escalation policies
│   ├── calibration.py      # offline Pareto-frontier threshold optimiser
│   ├── budget.py           # cost / latency / call-count guards
│   └── verifiers/          # rules · self-check · consistency · judge
├── benchmarks/             # run.py · accounting_ablation.py · datasets · plot_frontier.py
├── examples/               # quickstart · calibration_demo
├── tests/                  # 113 tests, all offline
├── docs/                   # architecture · verifiers · calibration
├── CHANGELOG.md · CITATION.cff · Makefile
```

## Tests

```bash
make test        # pytest tests/ — 113 tests, offline, no API keys
make lint        # ruff check .
make bench       # regenerate benchmarks/results.json and the chart
make ablation    # regenerate benchmarks/ablation.json (the correction table)
make calibrate   # print the calibration frontier
```

CI runs lint, the test suite and the offline benchmark on Python 3.11 and 3.12 for every push.

---

Built by [Darrshan Govender](https://github.com/darrshangovender) · [Agulhas Code](https://agulhascode.co.za)
