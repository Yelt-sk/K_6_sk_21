"""Детерминированная проверка ответов: Math-Verify + SymPy.

Вердикт даёт символьная математика, а не LLM: «1/2», «0.5» и «\\frac{2}{4}»
эквивалентны. LLM используется выше по пайплайну только для расшифровки
рукописи и комментария по ходу решения.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

import sympy as sp


class Verdict(str, Enum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    UNREADABLE = "unreadable"   # распознавание не уверено — ручная проверка
    MISSING = "missing"         # задание не найдено в работе


VERDICT_EMOJI = {
    Verdict.CORRECT: "✅",
    Verdict.INCORRECT: "❌",
    Verdict.UNREADABLE: "⚠️",
    Verdict.MISSING: "➖",
}

VERDICT_TEXT = {
    Verdict.CORRECT: "верно",
    Verdict.INCORRECT: "неверно",
    Verdict.UNREADABLE: "неразборчиво — проверьте вручную",
    Verdict.MISSING: "нет решения",
}


def _strip_const(latex: str) -> str:
    """Убирает '+ C' у неопределённых интегралов и мусорные обёртки."""
    s = latex.strip().strip("$").strip()
    # \text{cos}/\mathrm{sin}/\operatorname{ln} -> \cos/\sin/\ln (частый стиль VLM)
    s = re.sub(r"\\(?:text|mathrm|operatorname)\s*\{\s*([a-zA-Z]+)\s*\}", r"\\\1", s)
    s = re.sub(r"^[a-zA-Z]'?\s*\(\s*x\s*\)\s*=", "", s)      # f(x) = ..., f'(x) = ...
    s = re.sub(r"^[a-zA-Z]\s*=", "", s)                      # y = ...
    s = re.sub(r"[+\-]\s*(C|c|const)\s*$", "", s).strip()
    return s


def compare_answers(student_latex: str, key_latex: str) -> bool:
    """True, если ответ студента математически эквивалентен ключу."""
    student = _strip_const(student_latex)
    key = _strip_const(key_latex)
    if not student:
        return False

    # 1) Math-Verify: устойчивый парсинг «живого» LaTeX + проверка эквивалентности.
    # Таймауты отключены: на Windows они реализованы через multiprocessing
    # (спавн процессов на каждый вызов — медленно и шумно); выражения короткие.
    try:
        from math_verify import parse, verify

        gold = parse(f"${key}$", parsing_timeout=None)
        ans = parse(f"${student}$", parsing_timeout=None)
        if gold and ans and verify(gold, ans, timeout_seconds=None):
            return True
    except Exception:
        pass

    # 2) Fallback: latex2sympy + simplify(a - b) == 0
    try:
        from latex2sympy2_extended import latex2sympy

        a = latex2sympy(student)
        b = latex2sympy(key)
        if a is not None and b is not None:
            return sp.simplify(sp.expand(a - b)) == 0
    except Exception:
        pass

    # 3) Последний рубеж: посимвольное сравнение нормализованных строк
    norm = lambda s: re.sub(r"[\s{}\\,]", "", s)
    return norm(student) == norm(key) and bool(norm(student))


@dataclass
class TaskResult:
    num: int
    verdict: Verdict
    student_answer: str = ""
    key_answer: str = ""
    points: int = 0
    max_points: int = 1
    comment: str = ""


@dataclass
class GradeReport:
    results: list[TaskResult] = field(default_factory=list)
    needs_review: bool = False

    @property
    def score(self) -> int:
        return sum(r.points for r in self.results)

    @property
    def max_score(self) -> int:
        return sum(r.max_points for r in self.results)

    def to_text(self) -> str:
        lines = []
        for r in self.results:
            line = f"{VERDICT_EMOJI[r.verdict]} Задание {r.num}: {VERDICT_TEXT[r.verdict]}"
            if r.student_answer and r.verdict is not Verdict.MISSING:
                line += f"\n    распознано: {r.student_answer}"
            if r.verdict is Verdict.INCORRECT and r.key_answer:
                line += f"\n    правильный ответ: {r.key_answer}"
            if r.comment:
                line += f"\n    💬 {r.comment}"
            lines.append(line)
        lines.append(f"\nИтог: {self.score} / {self.max_score} баллов")
        if self.needs_review:
            lines.append("⚠️ Есть неразборчивые задания — нужна ручная проверка.")
        return "\n".join(lines)


def grade_work(recognized_tasks: list[dict], answer_key: dict) -> GradeReport:
    """Сверяет распознанную работу с ключом преподавателя.

    recognized_tasks: [{"num": 1, "answer_latex": "...", "illegible": false,
                        "comment": "..."}]  — выход модуля распознавания.
    answer_key: {"tasks": [{"num": 1, "answer": "...", "points": 2}]}
    """
    by_num = {t.get("num"): t for t in recognized_tasks}
    report = GradeReport()
    for key_task in answer_key["tasks"]:
        num = key_task["num"]
        max_pts = int(key_task.get("points", 1))
        rec = by_num.get(num)
        if rec is None or not (rec.get("answer_latex") or "").strip():
            report.results.append(TaskResult(
                num=num, verdict=Verdict.MISSING, key_answer=key_task["answer"],
                max_points=max_pts))
            continue
        if rec.get("illegible"):
            report.needs_review = True
            report.results.append(TaskResult(
                num=num, verdict=Verdict.UNREADABLE,
                student_answer=rec.get("answer_latex", ""),
                key_answer=key_task["answer"], max_points=max_pts,
                comment=rec.get("comment", "")))
            continue
        ok = compare_answers(rec["answer_latex"], key_task["answer"])
        report.results.append(TaskResult(
            num=num,
            verdict=Verdict.CORRECT if ok else Verdict.INCORRECT,
            student_answer=rec["answer_latex"],
            key_answer=key_task["answer"],
            points=max_pts if ok else 0,
            max_points=max_pts,
            comment=rec.get("comment", "")))
    return report
