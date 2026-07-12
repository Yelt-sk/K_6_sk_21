"""Проверка без ключа преподавателя: система сама строит эталонный ответ.

Лестница доверия (сверху вниз, чем ниже — тем меньше уверенность):
1. SymPy решает распознанное условие задачи сам — эталон математически
   гарантирован, потолок уверенности 90 (остаётся риск ошибки в чтении
   условия с фото).
2. SymPy не осилил — эталоном служит собственный ответ VLM
   (model_answer_latex); сверка всё равно символьная, но ключ модельный —
   потолок 60.
3. Нет ни того, ни другого — задание остаётся «не удалось сверить».
"""

from __future__ import annotations

import logging
import re

import sympy as sp

from .grader import GradeReport, Verdict, _strip_const, _try_parse, compare_answers
from . import grader

log = logging.getLogger(__name__)

_X = sp.Symbol("x")

# потолки уверенности по источнику эталона
CAP_SYMPY = 90
CAP_MODEL = 60


def _var_of(expr) -> sp.Symbol:
    """Переменная выражения. Парсеры создают x со своими assumptions
    (Symbol('x', real=True)) — для SymPy это ДРУГОЙ символ, чем Symbol('x'),
    поэтому переменную берём из самого выражения, а не заводим свою."""
    for s in expr.free_symbols:
        if s.name == "x":
            return s
    return next(iter(expr.free_symbols), _X)


def _parse_expr(latex: str):
    """Условие -> sympy-выражение (без f(x)=, \\int, dx и прочих обёрток)."""
    s = _strip_const(latex)
    s = re.sub(r"\\lim_\{[^}]*\}", "", s)       # предел разбираем отдельно
    s = re.sub(r"^\\int", "", s).strip()        # и интеграл тоже
    s = re.sub(r"\\[,;!]|\\ ", " ", s)          # LaTeX-спейсинг \, \; \! -> пробел
    s = re.sub(r"\bd\s*x\s*$", "", s).strip()   # хвост dx
    s = s.rstrip("\\").strip()
    if not s:
        return None
    expr = _try_parse(s)
    # math_verify.parse возвращает список [expr, str] — берём выражение
    if isinstance(expr, (list, tuple)):
        expr = next((e for e in expr if isinstance(e, sp.Basic)), None)
    return expr if isinstance(expr, sp.Basic) else None


def _solve_limit(problem_latex: str):
    m = re.search(r"\\lim_\{\s*x\s*\\to\s*([^}]+)\}", problem_latex)
    if not m:
        return None
    point_s = m.group(1).strip()
    point = sp.oo if "infty" in point_s else _try_parse(point_s)
    if isinstance(point, (list, tuple)):
        point = next((e for e in point if isinstance(e, sp.Basic)), None)
    expr = _parse_expr(problem_latex)
    if expr is None or point is None:
        return None
    return sp.limit(expr, _var_of(expr), point)


def _solve_equation(problem_latex: str):
    s = _strip_const(problem_latex)
    if "=" not in s:
        return None
    lhs, rhs = s.split("=", 1)
    a, b = _parse_expr(lhs), _parse_expr(rhs)
    if a is None or b is None:
        return None
    var = _var_of(a if a.free_symbols else b)
    roots = sp.solve(sp.Eq(a, b), var)
    if not roots:
        return None
    return roots


def solve_problem(problem_latex: str, operation: str) -> str | None:
    """Решает условие символьно. Возвращает LaTeX эталона или None."""
    if not problem_latex.strip():
        return None
    try:
        if operation == "limit" or "\\lim" in problem_latex:
            res = _solve_limit(problem_latex)
        elif operation == "equation" or "=" in _strip_const(problem_latex):
            roots = _solve_equation(problem_latex)
            if roots is None:
                return None
            return ",\\; ".join(sp.latex(r) for r in sorted(
                roots, key=lambda r: sp.re(r)))
        else:
            expr = _parse_expr(problem_latex)
            if expr is None:
                return None
            if operation == "integral" or "\\int" in problem_latex:
                res = sp.integrate(expr, _var_of(expr))
            elif operation == "derivative":
                res = sp.diff(expr, _var_of(expr))
            else:  # evaluate / other: пробуем упростить до значения
                res = sp.simplify(expr)
        if res is None or res.has(sp.Integral, sp.Derivative, sp.Limit):
            return None  # не досчитал — эталона нет
        return sp.latex(res)
    except Exception as e:
        log.debug("SymPy не решил %r (%s): %s", problem_latex, operation, e)
        return None


def build_auto_key(recognized_tasks: list[dict]) -> tuple[dict, dict[int, dict]]:
    """Строит ключ из распознанных условий.

    Возвращает (answer_key для grade_work, метаданные по заданиям:
    num -> {source: sympy|model|none, cap: int}).
    """
    key_tasks = []
    meta: dict[int, dict] = {}
    for t in recognized_tasks:
        num = t["num"]
        sympy_ans = solve_problem(t.get("problem_latex", ""),
                                  t.get("operation", "other"))
        model_ans = (t.get("model_answer_latex") or "").strip()
        if sympy_ans is not None:
            source, cap, answer = "sympy", CAP_SYMPY, sympy_ans
            # согласие модельного решения с SymPy — дополнительный сигнал
            if model_ans and compare_answers(model_ans, sympy_ans) is False:
                meta_note = "модельное решение расходится с SymPy"
            else:
                meta_note = ""
        elif model_ans:
            source, cap, answer = "model", CAP_MODEL, model_ans
            meta_note = ""
        else:
            source, cap, answer = "none", 0, ""
            meta_note = ""
        key_tasks.append({"num": num, "answer": answer, "points": 1})
        meta[num] = {"source": source, "cap": cap, "note": meta_note}
    return {"tasks": key_tasks}, meta


_SOURCE_TEXT = {
    "sympy": "эталон вычислен SymPy по распознанному условию",
    "model": "эталон построен моделью — не подтверждён символьно",
    "none": "не удалось получить эталонный ответ",
}


def grade_work_auto(
    recognized_tasks: list[dict],
    photo_quality: dict | None = None,
    second_pass: list[dict] | None = None,
) -> GradeReport:
    """Проверка без ключа: сам строим эталон, затем обычный grade_work
    с потолками уверенности по источнику эталона."""
    answer_key, meta = build_auto_key(recognized_tasks)
    report = grader.grade_work(recognized_tasks, answer_key,
                               photo_quality=photo_quality,
                               second_pass=second_pass)
    for r in report.results:
        m = meta.get(r.num, {"source": "none", "cap": 0, "note": ""})
        r.key_source = m["source"]
        if m["source"] == "none":
            # эталона нет вовсе — сверка невозможна
            if r.verdict in (Verdict.CORRECT, Verdict.INCORRECT):
                r.verdict = Verdict.UNCERTAIN
                r.points = 0
            r.confidence = min(r.confidence, 25)
            r.risk_reasons.append(_SOURCE_TEXT["none"])
            continue
        if r.confidence > m["cap"]:
            r.confidence = m["cap"]
        if m["source"] == "model":
            r.risk_reasons.append(_SOURCE_TEXT["model"])
        if m["note"]:
            r.confidence = min(r.confidence, 40)
            r.risk_reasons.append(m["note"])
    return report
