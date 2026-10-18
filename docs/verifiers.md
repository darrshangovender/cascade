# Verifiers

A verifier answers one question: *was the cheap model's answer good enough, or
should we escalate?* It returns a `Verdict(passed, confidence, cost_usd)`. The
policy escalates when the verdict failed or its `confidence` falls below the tier's threshold.

The verifier is the single most important design choice in a cascade. A perfect
verifier gives you the strong model's accuracy at the cheap model's cost. A
useless verifier gives you the strong model's cost with extra latency. Real
verifiers live in between, and you pick one per tier by trading its cost against
its reliability.

| Verifier | Extra calls | Signal | Best used on |
|---|---|---|---|
| `RuleVerifier` | 0 | Structural: non-empty, no refusal, matches a regex/schema/predicate | Every tier as a pre-filter; the top tier (always-accept) |
| `SelfCheckVerifier` | 1 (same tier) | The model grades its own answer YES/NO + confidence | Mid tiers — cheap, exploits the generation-verification gap |
| `ConsistencyVerifier` | N−1 (same tier) | Agreement across N samples; wide disagreement ⇒ escalate | Cheap tiers where N extra calls are still near-free |
| `JudgeVerifier` | 1 (stronger tier) | A stronger model scores the answer 0–10 | The penultimate tier, where a false accept is costly |

## Cost intuition

With list prices for `gpt-4o-mini : claude-sonnet-4-5 : claude-opus-4-7` of roughly
`1 : 20 : 33` per input token (see `PRICES` in `cascade/llm.py`):

- Consistency at N=5 on the **cheap** model ≈ 5 cheap calls ≈ **free** relative to one strong call.
- Consistency at N=5 on the **mid** model ≈ 5 mid calls ≈ **three strong calls** — it wipes out any saving. Use self-check (one call) on mid tiers instead.
- Even a self-check on the mid tier makes a mid answer cost about two mid calls, which is more than one strong call when mid and strong are priced within 2× of each other. In that regime drop the mid tier (`cascade-2tier` in the benchmark).
- Judge on the **strong** model to grade a **mid** answer costs a full strong call — only worth it when a wrong accept is expensive.

This is why the shipped benchmark uses **consistency on the cheap tier** and
**self-check on the mid tier**: it's the cost/signal sweet spot.

## The generation–verification gap

Self-check works because a model is often better at *spotting* an error than at
*avoiding* it — verifying "is this answer correct?" is an easier task than
producing the answer. The gap is model- and task-dependent; calibration measures
it empirically for your setup and sets thresholds accordingly.

## Writing your own

Subclass `Verifier` and implement `verify(query, response) -> Verdict`. Populate
`cost_usd` if you make LLM calls, so the budget accounting stays honest.
