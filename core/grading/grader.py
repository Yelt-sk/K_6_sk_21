"""Детерминированная проверка ответов: Math-Verify + SymPy + оценка надёжности.

Вердикт даёт символьная математика, а не LLM: «1/2», «0.5» и «\\frac{2}{4}»
эквивалентны. Помимо вердикта считаем уверенность 0–100 по проверяемым
сигналам: парсибельность ответа, согласованность шагов с ответом, качество
фото, самооценка модели, расхождение двух независимых проходов распознавания.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

import sympy as sp


class Verdict(str, Enum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    UNCERTAIN = "uncertain"     # ответ не удалось сверить символьно
    UNREADABLE = "unreadable"   # модель сама пометила фрагмент неразборчивым
    MISSING = "missing"         # задание не найдено в работе


VERDICT_EMOJI = {
    Verdict.CORRECT: "✅",
    Verdict.INCORRECT: "❌",
    Verdict.UNCERTAIN: "❓",
    Verdict.UNREADABLE: "⚠️",
    Verdict.MISSING: "➖",
}

VERDICT_TEXT = {
    Verdict.CORRECT: "верно",
    Verdict.INCORRECT: "неверно",
    Verdict.UNCERTAIN: "не удалось сверить — проверьте вручную",
    Verdict.UNREADABLE: "неразборчиво — проверьте вручную",
    Verdict.MISSING: "нет решения",
}

# пороги уверенности (0–100)
CONF_HIGH = 70   # >= можно доверять автозачёту
CONF_LOW = 40    # <  высокий риск ошибки распознавания


def _strip_const(latex: str) -> str:
    """Убирает '+ C' у неопределённых интегралов и мусорные обёртки."""
    s = latex.strip().strip("$").strip()
    # \text{cos}/\mathrm{sin}/\operatorname{ln} -> \cos/\sin/\ln (частый стиль VLM)
    s = re.sub(r"\\(?:text|mathrm|operatorname)\s*\{\s*([a-zA-Z]+)\s*\}", r"\\\1", s)
    s = re.sub(r"^[a-zA-Z]'?\s*\(\s*x\s*\)\s*=", "", s)      # f(x) = ..., f'(x) = ...
    s = re.sub(r"^[a-zA-Z]\s*=", "", s)                      # y = ...
    s = re.sub(r"[+\-]\s*(C|c|const)\s*$", "", s).strip()
    return s


# символы, допустимые в «здоровом» математическом LaTeX; @ % # ? и управляющие
# коды — типичные следы испорченного распознавания
_VALID_MATH = re.compile(r"^[0-9a-zA-Z\s\\{}()\[\]+\-*/^_=.,:;'|<>!~&$Ѐ-ӿ]*$")


def _looks_like_math(latex: str) -> bool:
    """Похожа ли строка на корректный LaTeX (а не на обрывки распознавания)."""
    if not latex or any(ord(ch) < 32 and ch not in "\n\t" for ch in latex):
        return False
    if not _VALID_MATH.match(latex):
        return False
    return latex.count("{") == latex.count("}")


def _try_parse(latex: str):
    """LaTeX -> sympy-выражение или None, двумя парсерами."""
    try:
        from math_verify import parse

        parsed = parse(f"${latex}$", parsing_timeout=None)
        if parsed:
            return parsed
    except Exception:
        pass
    try:
        from latex2sympy2_extended import latex2sympy

        expr = latex2sympy(latex)
        if expr is not None:
            return expr
    except Exception:
        pass
    return None


def compare_answers(student_latex: str, key_latex: str) -> bool | None:
    """Эквивалентен ли ответ студента ключу.

    True/False — сверка состоялась; None — ответ не удалось разобрать
    математически (испорченное распознавание, а не ошибка студента).
    """
    student = _strip_const(student_latex)
    key = _strip_const(key_latex)
    if not student:
        return None
    if not _looks_like_math(student):
        return None  # следы испорченного распознавания — не «неверно», а «не знаем»

    # 1) Math-Verify: устойчивый парсинг «живого» LaTeX + проверка эквивалентности.
    # Таймауты отключены: на Windows они реализованы через multiprocessing
    # (спавн процессов на каждый вызов — медленно и шумно); выражения короткие.
    try:
        from math_verify import parse, verify

        gold = parse(f"${key}$", parsing_timeout=None)
        ans = parse(f"${student}$", parsing_timeout=None)
        if gold and ans:
            return bool(verify(gold, ans, timeout_seconds=None))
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

    # 3) Разобрать не удалось: посимвольное совпадение = верно, иначе «не знаем»
    norm = lambda s: re.sub(r"[\s{}\\,]", "", s)
    if norm(student) == norm(key) and norm(student):
        return True
    return None


@dataclass
class TaskResult:
    num: int
    verdict: Verdict
    student_answer: str = ""
    key_answer: str = ""
    points: int = 0
    max_points: int = 1
    comment: str = ""
    confidence: int = 100          # 0–100, оценка надёжности распознавания
    risk_reasons: list[str] = field(default_factory=list)
    key_source: str = "manual"     # manual | sympy | model | none — откуда эталон
    steps: list[str] = field(default_factory=list)  # распознанный ход решения


@dataclass
class GradeReport:
    results: list[TaskResult] = field(default_factory=list)
    photo_warnings: list[str] = field(default_factory=list)

    @property
    def score(self) -> int:
        return sum(r.points for r in self.results)

    @property
    def max_score(self) -> int:
        return sum(r.max_points for r in self.results)

    @property
    def confidence(self) -> int:
        """Уверенность по работе в целом — по самому слабому заданию."""
        graded = [r.confidence for r in self.results if r.verdict is not Verdict.MISSING]
        return min(graded) if graded else 0

    @property
    def needs_review(self) -> bool:
        return any(r.confidence < CONF_HIGH or
                   r.verdict in (Verdict.UNCERTAIN, Verdict.UNREADABLE)
                   for r in self.results)

    def to_text(self) -> str:
        lines = []
        for r in self.results:
            line = f"{VERDICT_EMOJI[r.verdict]} Задание {r.num}: {VERDICT_TEXT[r.verdict]}"
            if r.student_answer and r.verdict is not Verdict.MISSING:
                line += f"\n    распознано: {r.student_answer}"
            if r.verdict is Verdict.INCORRECT and r.key_answer:
                line += f"\n    правильный ответ: {r.key_answer}"
            if r.confidence < CONF_HIGH:
                line += (f"\n    ⚠ уверенность {r.confidence}%: "
                         + "; ".join(r.risk_reasons))
            if r.comment:
                line += f"\n    💬 {r.comment}"
            lines.append(line)
        lines.append(f"\nИтог: {self.score} / {self.max_score} баллов "
                     f"(уверенность {self.confidence}%)")
        if self.photo_warnings:
            lines.append("📷 " + "; ".join(self.photo_warnings))
        if self.needs_review:
            lines.append("⚠️ Есть задания с высоким риском ошибки — нужна ручная проверка.")
        return "\n".join(lines)


def _steps_consistent(rec: dict) -> bool | None:
    """Совпадает ли последний распознанный шаг с финальным ответом.

    None — шагов нет или сверить не удалось (не наказываем).
    """
    steps = rec.get("steps_latex") or []
    answer = rec.get("answer_latex") or ""
    if not steps or not answer.strip():
        return None
    return compare_answers(steps[-1], answer)


def grade_work(
    recognized_tasks: list[dict],
    answer_key: dict,
    photo_quality: dict | None = None,
    second_pass: list[dict] | None = None,
) -> GradeReport:
    """Сверяет распознанную работу с ключом и оценивает надёжность.

    recognized_tasks: [{"num", "answer_latex", "steps_latex", "illegible",
                        "confidence", "comment"}] — выход распознавания.
    answer_key: {"tasks": [{"num": 1, "answer": "...", "points": 2}]}
    photo_quality: {"penalty": int, "warnings": [str]} из препроцессинга.
    second_pass: результат независимого второго прохода распознавания
                 (режим «двойная проверка») — расхождение с первым снижает
                 уверенность сильнее любого другого сигнала.
    """
    by_num = {t.get("num"): t for t in recognized_tasks}
    second_by_num = {t.get("num"): t for t in (second_pass or [])}
    quality = photo_quality or {}
    quality_penalty = int(quality.get("penalty", 0))

    report = GradeReport(photo_warnings=list(quality.get("warnings", [])))

    for key_task in answer_key["tasks"]:
        num = key_task["num"]
        max_pts = int(key_task.get("points", 1))
        rec = by_num.get(num)

        if rec is None or not (rec.get("answer_latex") or "").strip():
            report.results.append(TaskResult(
                num=num, verdict=Verdict.MISSING, key_answer=key_task["answer"],
                max_points=max_pts, confidence=100 - quality_penalty,
                risk_reasons=(["на фото не найдено задание — возможно, "
                               "оно на другой странице"] if rec is None else [])))
            continue

        confidence = 100 - quality_penalty
        reasons = list(quality.get("warnings", []))

        # самооценка модели
        model_conf = rec.get("confidence")
        if isinstance(model_conf, (int, float)) and model_conf < 0.7:
            confidence -= 30
            reasons.append("модель не уверена в прочтении")
        if rec.get("illegible"):
            confidence -= 60
            reasons.append("фрагмент помечен как неразборчивый")

        # согласованность шагов с финальным ответом
        if _steps_consistent(rec) is False:
            confidence -= 20
            reasons.append("последний шаг решения не совпадает с распознанным ответом")

        # расхождение независимых проходов распознавания
        if second_by_num:
            other = second_by_num.get(num)
            other_ans = (other or {}).get("answer_latex", "")
            if not other_ans.strip():
                confidence -= 25
                reasons.append("второй проход не нашёл это задание")
            elif compare_answers(rec["answer_latex"], other_ans) is not True:
                confidence -= 40
                reasons.append("два прохода распознавания прочитали ответ по-разному")

        # символьная сверка с ключом
        ok = compare_answers(rec["answer_latex"], key_task["answer"])
        if ok is None:
            confidence -= 40
            reasons.append("ответ не удалось разобрать математически "
                           "(вероятно, испорчен при распознавании)")
            verdict, points = Verdict.UNCERTAIN, 0
        elif rec.get("illegible"):
            verdict, points = Verdict.UNREADABLE, 0
        else:
            verdict = Verdict.CORRECT if ok else Verdict.INCORRECT
            points = max_pts if ok else 0

        report.results.append(TaskResult(
            num=num, verdict=verdict,
            student_answer=rec["answer_latex"],
            key_answer=key_task["answer"],
            points=points, max_points=max_pts,
            comment=rec.get("comment", ""),
            confidence=max(0, min(100, confidence)),
            risk_reasons=reasons))
    return report
