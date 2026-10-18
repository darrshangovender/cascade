"""Consistency verifier — sample the tier N times and measure agreement.

Self-consistency as a *verifier*: if a model gives the same answer across
several samples, it's more likely correct; wide disagreement is a strong
escalation signal. Confidence is the fraction of samples matching the modal
answer. Costs N-1 extra calls, so it's used on tiers where being wrong is
expensive but the model is cheap.
"""

from __future__ import annotations

from collections import Counter

from cascade.grading import canonical_number, final_number, normalise_text
from cascade.llm import LLM
from cascade.types import LLMResponse, Query, Verdict
from cascade.verifiers.base import Verifier


class ConsistencyVerifier(Verifier):
    """Agreement across N samples from the same model."""

    name = "consistency"

    def __init__(self, model: LLM, n: int = 5, accept_threshold: float = 0.6) -> None:
        if n < 2:
            raise ValueError("consistency needs n >= 2")
        self.model = model
        self.n = n
        self.accept_threshold = accept_threshold

    def verify(self, query: Query, response: LLMResponse) -> Verdict:
        answers = [_norm(response.text)]
        extra_cost = 0.0
        extra_latency = 0.0
        # Vary the prompt slightly per sample so the deterministic mock differs.
        for i in range(self.n - 1):
            r = self.model.complete(f"{query.text}\n[sample {i}]", system=query.system)
            answers.append(_norm(r.text))
            extra_cost += r.cost_usd
            extra_latency += r.latency_ms
        counts = Counter(answers)
        modal, _modal_count = counts.most_common(1)[0]
        candidate = _norm(response.text)
        # Confidence is the support for *this* candidate, not for whatever the
        # modal answer happens to be. Reporting the modal share meant a candidate
        # the other samples contradicted (say 1 vote against 4) still carried
        # confidence 0.8 — and the cascade picks its winner by confidence, so an
        # exhausted route could return the answer its own verifier had rejected.
        # When the candidate *is* modal the two are identical, so the accept path
        # is unchanged.
        agreement = counts[candidate] / len(answers)
        # The candidate is accepted only if it *is* the modal answer AND
        # agreement clears the threshold.
        passed = candidate == modal and agreement >= self.accept_threshold
        reason = f"agreement={agreement:.2f} over {len(answers)} samples"
        verdict = Verdict(
            passed,
            agreement,
            reason,
            cost_usd=extra_cost,
            model_calls=self.n - 1,
            latency_ms=extra_latency,
        )
        return self._tag(verdict)


def _norm(text: str) -> str:
    """Normalise an answer for voting.

    Numeric answers use the same convention as :func:`cascade.grading.grade`
    (the number after the last ``answer:`` / ``answer is`` marker, else the last
    number; commas and currency symbols ignored), so ``"1,234"``, ``"$1234"`` and
    ``"1234.0"`` vote together and ``"1,234"`` no longer collapses to ``"1"``.
    Text answers are compared lowercased with whitespace and edge punctuation
    trimmed.
    """
    number = final_number(text)
    if number is not None:
        return canonical_number(number)
    return normalise_text(text)
