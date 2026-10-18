"""The cascade executor.

Given an ordered list of tiers (each: a model + its verifier), run a query
through them starting at ``entry_tier``:

    for tier in tiers[entry:]:
        answer  = tier.model.complete(query)
        verdict = tier.verifier.verify(query, answer)
        if policy.accept(tier, verdict): return answer
        # else escalate to the next tier

Budget breaches stop escalation early and return the best answer so far. Every
attempt is recorded as a ``Step`` for the trace.
"""

from __future__ import annotations

from dataclasses import dataclass

from cascade.budget import Budget, BudgetExceeded
from cascade.llm import LLM
from cascade.policy import Policy
from cascade.types import Query, RouteResult, Step
from cascade.verifiers.base import Verifier


@dataclass
class Tier:
    """One rung of the cascade: a model plus the verifier that gates it."""

    model: LLM
    verifier: Verifier

    @property
    def name(self) -> str:
        return self.model.model


class Cascade:
    """Executes a query through an ordered list of tiers under a policy."""

    def __init__(self, tiers: list[Tier], policy: Policy) -> None:
        if not tiers:
            raise ValueError("cascade needs at least one tier")
        self.tiers = tiers
        self.policy = policy

    def run(
        self,
        query: Query,
        entry_tier: int = 0,
        budget: Budget | None = None,
    ) -> RouteResult:
        budget = budget or Budget()
        entry = max(entry_tier, query.min_tier)
        entry = min(entry, len(self.tiers) - 1)

        steps: list[Step] = []
        best_step: Step | None = None
        breach: BudgetExceeded | None = None
        # Spend from a call that completed but could not be recorded as a step (see below).
        lost_cost = lost_latency = 0.0

        for idx in range(entry, len(self.tiers)):
            tier = self.tiers[idx]
            is_last = idx == len(self.tiers) - 1
            resp = tier.model.complete(query.text, system=query.system)
            try:
                budget.charge(resp.cost_usd, resp.latency_ms)
            except BudgetExceeded as exc:
                # The call already ran and was paid for, but its answer was never verified, so
                # it is not a candidate. The money is still spent: the result must report it.
                breach = exc
                lost_cost += resp.cost_usd
                lost_latency += resp.latency_ms
                break
            verdict = tier.verifier.verify(query, resp)
            overspent: BudgetExceeded | None = None
            try:
                # Charge the verifier's own LLM spend and time (0 for rule-based). Its calls
                # are spend but not answer-generation calls, so they do not count towards
                # ``max_calls``.
                budget.charge(verdict.cost_usd, verdict.latency_ms, count=False)
            except BudgetExceeded as exc:
                overspent = exc  # the verifier already ran: keep its verdict, then stop

            accepted = self.policy.accept(idx, verdict, is_last)
            step = Step(tier=idx, response=resp, verdict=verdict, escalated=not accepted)
            steps.append(step)
            if best_step is None or verdict.confidence > best_step.verdict.confidence:
                best_step = step

            if accepted:
                return self._result(query, steps, step, lost_cost, lost_latency)
            if overspent is not None:
                breach = overspent
                break

        if not steps:
            # The budget tripped before any tier produced a verdict, so there is
            # no "best answer so far" to fall back on. Surface the breach rather
            # than returning a RouteResult with an empty answer, which the caller
            # would have no way to tell apart from a model that said nothing.
            raise breach if breach is not None else BudgetExceeded("no tier ran")

        # Escalation exhausted or budget hit: return the highest-confidence step.
        winning = best_step or steps[-1]
        return self._result(query, steps, winning, lost_cost, lost_latency)

    @staticmethod
    def _result(
        query: Query,
        steps: list[Step],
        winning: Step,
        lost_cost: float = 0.0,
        lost_latency: float = 0.0,
    ) -> RouteResult:
        return RouteResult(
            query=query,
            answer=winning.response.text,
            final_tier=winning.tier,
            steps=steps,
            total_cost_usd=lost_cost + sum(s.response.cost_usd + s.verdict.cost_usd for s in steps),
            total_latency_ms=lost_latency
            + sum(s.response.latency_ms + s.verdict.latency_ms for s in steps),
        )
