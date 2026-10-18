# Calibration

The escalation thresholds are the cascade's tuning knobs. Set them too low and
you accept wrong cheap answers (accuracy drops). Set them too high and you
escalate everything to the strong model (cost balloons). `calibration.py` finds
the thresholds that hit a **target accuracy at minimum cost**, offline, against a
labelled set.

## The method

It's a constrained optimisation over the accuracy/cost Pareto frontier:

1. **Sweep** a grid of candidate thresholds per tier (the last tier has none —
   there's nothing above it to escalate to).
2. **Simulate** the full cascade over the calibration set for each threshold
   vector, recording `(accuracy, mean_cost, mean_calls)`.
3. **Filter to the Pareto frontier** — drop any point that another beats on both
   accuracy and cost.
4. **Choose**: among frontier points meeting the accuracy target, take the
   cheapest. If none meet it, take the most accurate (best effort) and flag it.

Because the offline `MockLLM` is deterministic, the simulation is exact and the
chosen thresholds are fully reproducible.

## What the frontier looks like

From `examples/calibration_demo.py` (offline `MockLLM`, synthetic 80-item set,
prices from `cascade/llm.py`). `tiers` counts answer-generation calls;
`model_calls` adds every verifier call:

```
target=0.60 [MET]  thresholds=(0.0, 0.0, 0.0)  acc=0.662  cost=$0.00013/q  tiers=1.60  model_calls=6.00
target=0.75 [MET]  thresholds=(0.7, 0.0, 0.0)  acc=0.800  cost=$0.00021/q  tiers=2.09  model_calls=6.79
target=0.90 [MET]  thresholds=(0.85, 0.7, 0.0)  acc=0.900  cost=$0.00027/q  tiers=2.44  model_calls=7.33
```

Accuracy and cost rise together, monotonically, which is the trade-off you
would expect. Whether any point on the curve is cheaper than simply calling the
strong model depends on the price gap between tiers; see the README's Results
section for the comparison against single-model baselines.

## Recalibrating in production

Thresholds drift as models change (a provider ships a better cheap model, your
prompt evolves). Re-run `calibrate()` on a fresh labelled sample whenever:

- you swap any model in the cascade,
- your traffic's difficulty distribution shifts,
- your accuracy or cost target changes.

Keep a small (100–300 item) labelled calibration set in version control and
recalibrate in CI, the same way you'd re-run an eval suite.
