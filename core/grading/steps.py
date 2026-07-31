"""Разбор хода решения: где именно цепочка шагов «ломается».

Каждый переход между соседними распознанными шагами проверяется символьно:
если шаг i+1 не эквивалентен шагу i — вероятная ошибка именно здесь.
Шаги с операцией (\\int, \\lim) сначала «решаются» через autonomous, потом
сравниваются с последующим шагом. Непроверяемые переходы честно помечаются
None («не удалось проверить»), а не выдаются за ошибку.
"""

from __future__ import annotations

from .autonomous import solve_problem
from .grader import compare_answers


def _step_equiv(a: str, b: str) -> bool | None:
    """Эквивалентен ли шаг b шагу a (True/False/None-неизвестно)."""
    direct = compare_answers(b, a)
    if direct is not None:
        return direct
    # шаг-операция: вычисляем его результат и сравниваем со следующим шагом
    if "\\int" in a:
        solved = solve_problem(a, "integral")
        if solved is not None:
            return compare_answers(b, solved)
    if "\\lim" in a:
        solved = solve_problem(a, "limit")
        if solved is not None:
            return compare_answers(b, solved)
    return None


def analyze_steps(steps: list[str]) -> dict | None:
    """[{шаги}] -> {"transitions": [True|False|None, ...], "error_at": i|None}.

    transitions[i] — корректен ли переход от шага i к шагу i+1;
    error_at — индекс первого сломанного перехода (ошибка появляется на
    шаге error_at+1, в человеческой нумерации error_at+2).
    """
    steps = [s for s in (steps or []) if s and s.strip()]
    if len(steps) < 2:
        return None
    transitions: list[bool | None] = []
    error_at = None
    for i in range(len(steps) - 1):
        ok = _step_equiv(steps[i], steps[i + 1])
        transitions.append(ok)
        if ok is False and error_at is None:
            error_at = i
    return {"transitions": transitions, "error_at": error_at}
