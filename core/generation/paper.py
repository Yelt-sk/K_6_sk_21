"""Сборка вариантов контрольной из генераторов задач."""

from __future__ import annotations

import random
from dataclasses import dataclass

from .generators import TOPICS, Problem


@dataclass
class Variant:
    number: int
    problems: list[Problem]


def build_variants(
    topic: str,
    difficulty: int,
    n_variants: int,
    n_problems: int = 5,
    seed: int | None = None,
) -> list[Variant]:
    """Генерирует варианты без повторяющихся задач между вариантами.

    Внутри варианта сложность нарастает: первые задачи проще выбранного
    уровня, последняя — на уровне (обычная структура контрольной).
    """
    if topic not in TOPICS:
        raise ValueError(f"Неизвестная тема: {topic!r}. Доступны: {list(TOPICS)}")
    _, gen = TOPICS[topic]
    rng = random.Random(seed)
    seen: set[tuple] = set()
    variants = []
    for v in range(1, n_variants + 1):
        problems = []
        for i in range(n_problems):
            # раскладка сложности: ~40% задач на ступень ниже для разогрева
            d = max(1, difficulty - 1) if i < max(1, int(n_problems * 0.4)) else difficulty
            for _ in range(200):  # защита от зацикливания на узких темах
                p = gen(rng, d)
                if p.params not in seen:
                    seen.add(p.params)
                    problems.append(p)
                    break
            else:
                problems.append(p)  # банк исчерпан — допускаем повтор
        variants.append(Variant(number=v, problems=problems))
    return variants
