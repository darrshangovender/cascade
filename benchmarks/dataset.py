"""Synthetic labelled benchmark sets (all generated in code; no real or client data).

Deterministic (seeded), so the whole benchmark is reproducible offline.
``make_dataset`` items embed their gold answer + difficulty via the [GOLD:...] sentinel the
MockLLM reads.
"""

from __future__ import annotations

import random

from cascade.calibration import CalibrationItem
from cascade.types import Query


def make_dataset(n: int = 200, seed: int = 42) -> list[CalibrationItem]:
    rng = random.Random(seed)
    items: list[CalibrationItem] = []
    for i in range(n):
        # Realistic production traffic is dominated by easy queries with a
        # long tail of hard ones — roughly 60% easy / 25% medium / 15% hard.
        # This skew is *why* cascades save money: the cheap model handles the
        # bulk, and the expensive model is reserved for the residual tail.
        roll = rng.random()
        if roll < 0.60:
            difficulty = rng.uniform(0.05, 0.30)
        elif roll < 0.85:
            difficulty = rng.uniform(0.30, 0.60)
        else:
            difficulty = rng.uniform(0.60, 0.95)
        difficulty = round(difficulty, 2)
        gold = str(rng.randint(0, 999))
        prompt = (
            f"Benchmark item {i} (difficulty {difficulty}). Answer with a number. "
            f"[GOLD:{gold}||{difficulty}]"
        )
        items.append(CalibrationItem(query=Query(prompt), gold=gold))
    return items


_ARITHMETIC_TEMPLATES = (
    # (template, gold function) — every gold is computed, never hand-typed.
    (
        "What is {a} multiplied by {b}?",
        lambda a, b, c: a * b,
    ),
    (
        "A crate holds {a} boxes and each box holds {b} bolts. A site receives {c} crates. "
        "How many bolts does it receive?",
        lambda a, b, c: a * b * c,
    ),
    (
        "A haul truck carries {a} tonnes per trip and makes {b} trips per shift. Over {c} "
        "shifts, how many tonnes does it carry?",
        lambda a, b, c: a * b * c,
    ),
    (
        "A stockpile holds {a}00 tonnes. Trucks remove {b} tonnes per load for {c} loads. "
        "How many tonnes remain?",
        lambda a, b, c: a * 100 - b * c,
    ),
    (
        "A conveyor moves {a} tonnes per hour. It runs {b} hours a day but is down for "
        "{c} hours of that for maintenance. How many tonnes does it move in a day?",
        lambda a, b, c: a * (b - c),
    ),
)


def make_arithmetic_dataset(n: int = 40, seed: int = 1) -> list[CalibrationItem]:
    """Synthetic arithmetic word problems for the optional real-model benchmark.

    No ``[GOLD]`` sentinel: real models must actually compute the answer. Golds
    are computed from the template, so they are correct by construction. The
    scenarios are invented; none of this is real operational data.
    """
    rng = random.Random(seed)
    items: list[CalibrationItem] = []
    for _ in range(n):
        template, fn = _ARITHMETIC_TEMPLATES[rng.randrange(len(_ARITHMETIC_TEMPLATES))]
        a, b = rng.randint(12, 99), rng.randint(6, 24)
        c = rng.randint(2, min(b - 1, 9))
        question = template.format(a=a, b=b, c=c)
        prompt = f"{question} Reply with the final number only."
        items.append(CalibrationItem(query=Query(prompt), gold=str(fn(a, b, c))))
    return items
