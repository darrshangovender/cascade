# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.1] - 2026-10-14

This release corrects the benchmark headline. The 0.1.0 README said "94% of the
strongest model's accuracy at 34% lower cost, 1.69 model calls per query". On the same
synthetic set the corrected figures are **94% of strong-only accuracy at +50% cost, 6.14
model calls per query** for the 3-tier cascade, and 99% of accuracy at 5% lower cost for a
2-tier cascade. `python benchmarks/accounting_ablation.py` reproduces the old figures and
shows which correction moved which number.

### Fixed
- **Pricing.** `claude-opus-4-7` was priced at the retired Opus 4 / 4.1 rate ($15 / $75 per
  million tokens); the list price is $5 / $25. This is what turned a 34% saving into a 50%
  premium: the strong tier was overstated 3x, which made every escalation-avoiding strategy
  look cheaper than it is. Anthropic prices re-checked against the pricing page on 2026-10-14.
- **Call counting.** "1.69 model calls per query" counted answer calls only. Routes also make
  verifier calls (four consistency samples on the cheap tier, a self-check on the mid tier).
  `RouteResult.n_model_calls` and the benchmark now report all of them (6.14 per query for the
  3-tier cascade).
- **Grading.** The grader treated an answer as correct when either string contained the other,
  so gold `"4"` accepted answer `"42"` and `"Par"` accepted `"Paris"`. Grading is now an exact
  numeric match on the answer's final number, or a whole-token match for text
  (`cascade.grading`). On the bundled mock benchmark this does not change the numbers (the mock's
  wrong answers are the gold plus or minus one), but it changes real-model grading and any
  calibration run on real outputs.
- The grader reads South African grouped numbers (`R47 880`) and leading-dot decimals (`.5`); it used
  to read `R47 880` as 880.
- `ConsistencyVerifier` confidence is now the support for the candidate answer, not for the modal
  answer, so a candidate its own samples contradict can no longer win an exhausted route.
- `ConsistencyVerifier` vote normalisation uses the grader's number convention: `"1,234"` and
  `"1,235"` used to both become `"1"` and count as full agreement.
- Route latency and the latency cap ignored verifier calls (four sequential consistency samples
  on the cheap tier alone); `Verdict.latency_ms` is now charged and included in `total_latency_ms`.
- Grading compares exact `Decimal` values, not floats within a tolerance (`1000000001` used to equal
  `1000000000`), reads the unicode minus and en dash as minus signs, and reads exponents (`1e5`).
- A verifier whose calls tip the budget no longer discards its verified answer, and the cost of a call
  that breached the cap is included in `total_cost_usd` (it used to be dropped from the total).
- A budget breach before any tier produced a verdict raises `BudgetExceeded` instead of returning
  an empty answer or failing on an empty step list.
- The optional real-model dataset had a stockpile problem whose gold did not match its question
  (the text said `a` tonnes, the gold used `a * 100`). The question now states the number the gold
  is computed from, and a test re-derives every gold from the question text.
- Lint is clean (`ruff check .`), `Difficulty` is a `StrEnum`, the unused `plot` extra is gone, the
  mock `results.json` quoted in the README is no longer git-ignored, and the docs say a verdict must be
  `passed` as well as confident to be accepted.

### Added
- `benchmarks/accounting_ablation.py`: re-creates the 0.1.0 grading and prices and applies the
  corrections one at a time (`benchmarks/ablation.json`).
- A 2-tier (cheap -> strong) cascade row in the benchmark, `benchmarks/plot_frontier.py` (pure SVG),
  `examples/calibration_demo.py`, and docs for calibration and verifiers.
- Optional real-model benchmark: `python benchmarks/run.py --provider anthropic` (needs
  `ANTHROPIC_API_KEY`; not run for the published numbers). Covered offline by a fake-client test.
- Prices for the Claude 5.5 family; an unknown model now warns once instead of silently using a
  placeholder price.
- Tests: 43 -> 113, all offline.
- `CHANGELOG.md`, `CITATION.cff`, `Makefile`, CI lint gate and benchmark step.

## [0.1.0] - 2026-10-09

### Added
- Verifier-gated model cascade: `Cascade`, `Router`, `Tier`, escalation policies and per-route
  budgets.
- Verifiers: rules, self-check, consistency, judge.
- Heuristic and LLM difficulty estimators that pick the entry tier.
- Offline Pareto-frontier threshold calibration (`calibrate`).
- Deterministic offline `MockLLM` and a reproducible synthetic benchmark.
