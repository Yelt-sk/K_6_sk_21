"""Параметризованные генераторы задач.

Каждый генератор сэмплирует параметры через random.Random, строит выражение
в SymPy и получает эталонный ответ символьно — ответ корректен по построению.
LaTeX держим в подмножестве, которое умеет рендерить matplotlib mathtext
(без \\operatorname, \\text, \\begin{...}).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import sympy as sp

x = sp.Symbol("x")

_LTX = dict(ln_notation=True)


def _latex(expr) -> str:
    return sp.latex(expr, **_LTX)


@dataclass
class Problem:
    topic: str                 # ключ темы (см. TOPICS)
    prompt: str                # текст задания («Найдите производную функции»)
    formula_latex: str         # условие в LaTeX
    answer_latex: str          # эталонный ответ в LaTeX
    params: tuple = field(default_factory=tuple)  # для контроля уникальности


def _nz(rng: random.Random, lo: int, hi: int) -> int:
    """Ненулевое целое из [lo, hi]."""
    v = 0
    while v == 0:
        v = rng.randint(lo, hi)
    return v


# ---------------------------------------------------------------- производная

def gen_derivative(rng: random.Random, difficulty: int) -> Problem:
    if difficulty <= 1:
        a, b, c = _nz(rng, -7, 7), _nz(rng, -9, 9), rng.randint(-9, 9)
        n = rng.randint(2, 4)
        f = a * x**n + b * x + c
    elif difficulty == 2:
        a, b = _nz(rng, -5, 5), _nz(rng, 1, 4)
        trig = rng.choice([sp.sin, sp.cos, sp.exp])
        f = a * x**rng.randint(1, 3) * trig(b * x)
    else:
        a, b = _nz(rng, 1, 5), _nz(rng, 1, 6)
        kind = rng.choice(["quot", "ln", "chain"])
        if kind == "quot":
            f = (a * x**2 + b) / (x**2 + _nz(rng, 1, 5))
        elif kind == "ln":
            f = sp.ln(a * x**2 + b)
        else:
            f = sp.sin(a * x**2 + b) ** 2

    ans = sp.simplify(sp.diff(f, x))
    return Problem(
        topic="derivative",
        prompt="Найдите производную функции",
        formula_latex=f"f(x) = {_latex(f)}",
        answer_latex=f"f'(x) = {_latex(ans)}",
        params=("d", difficulty, sp.srepr(f)),
    )


# ------------------------------------------------------------------- интеграл

def gen_integral(rng: random.Random, difficulty: int) -> Problem:
    if difficulty <= 1:
        a, b = _nz(rng, -6, 6), _nz(rng, -9, 9)
        n = rng.randint(1, 3)
        f = a * x**n + b
    elif difficulty == 2:
        a = _nz(rng, 1, 5)
        f = rng.choice([
            sp.sin(a * x),
            sp.cos(a * x),
            sp.exp(a * x),
            (x + _nz(rng, 1, 6)) ** rng.randint(2, 4),
        ])
    else:
        a = _nz(rng, 1, 5)
        f = rng.choice([
            x * sp.exp(a * x),          # по частям
            x * sp.sin(a * x),          # по частям
            1 / (a * x + _nz(rng, 1, 8)),
            x / (x**2 + _nz(rng, 1, 9)),
        ])

    ans = sp.integrate(f, x)
    return Problem(
        topic="integral",
        prompt="Вычислите неопределённый интеграл",
        formula_latex=_latex(sp.Integral(f, x)),
        answer_latex=f"{_latex(ans)} + C",
        params=("i", difficulty, sp.srepr(f)),
    )


# --------------------------------------------------------------------- предел

def gen_limit(rng: random.Random, difficulty: int) -> Problem:
    if difficulty <= 1:
        a, b, c = _nz(rng, -5, 5), _nz(rng, -7, 7), rng.randint(-9, 9)
        x0 = rng.randint(-3, 3)
        f = a * x**2 + b * x + c
        point = sp.Integer(x0)
    elif difficulty == 2:
        # неопределённость 0/0: (x-r1)(x-r2)/(x-r1). SymPy сокращает дробь
        # при построении, поэтому условие собираем в LaTeX вручную.
        r1 = _nz(rng, -5, 5)
        r2 = _nz(rng, -5, 5)
        while r2 == r1:
            r2 = _nz(rng, -5, 5)
        num = sp.expand((x - r1) * (x - r2))
        den = x - r1
        ans = sp.limit(sp.cancel(num / den), x, r1)
        return Problem(
            topic="limit",
            prompt="Вычислите предел",
            formula_latex=(rf"\lim_{{x \to {r1}}} "
                           rf"\frac{{{_latex(num)}}}{{{_latex(den)}}}"),
            answer_latex=_latex(ans),
            params=("l", difficulty, r1, r2),
        )
    else:
        a, b = _nz(rng, 1, 6), _nz(rng, 1, 6)
        kind = rng.choice(["sinx", "inf"])
        if kind == "sinx":
            f = sp.sin(a * x) / (b * x)
            point = sp.Integer(0)
        else:
            c, d = _nz(rng, 1, 7), _nz(rng, 1, 7)
            f = (a * x**2 + c) / (b * x**2 + d * x)
            point = sp.oo

    ans = sp.limit(f, x, point)
    point_ltx = r"\infty" if point == sp.oo else _latex(point)
    return Problem(
        topic="limit",
        prompt="Вычислите предел",
        formula_latex=rf"\lim_{{x \to {point_ltx}}} {_latex(f)}",
        answer_latex=_latex(ans),
        params=("l", difficulty, sp.srepr(f), str(point)),
    )


# -------------------------------------------------------- квадратные уравнения

def gen_quadratic(rng: random.Random, difficulty: int) -> Problem:
    if difficulty <= 1:
        r1, r2 = rng.randint(-6, 6), rng.randint(-6, 6)
        while r1 == r2 == 0:  # вырожденное x^2 = 0 не предлагаем
            r2 = rng.randint(-6, 6)
        a = 1
    elif difficulty == 2:
        r1, r2 = rng.randint(-9, 9), rng.randint(-9, 9)
        while r1 == r2 == 0:
            r2 = rng.randint(-9, 9)
        a = _nz(rng, 2, 3)
    else:
        # иррациональные корни: подбираем c так, чтобы D > 0 и не был квадратом
        while True:
            a, b, c = _nz(rng, 1, 4), _nz(rng, -9, 9), _nz(rng, -9, 9)
            disc = b * b - 4 * a * c
            if disc > 0 and sp.sqrt(disc) != int(sp.sqrt(disc)):
                break
        eq = sp.expand(a * x**2 + b * x + c)
        roots = sorted(sp.solve(sp.Eq(eq, 0), x), key=lambda r: sp.re(r))
        ans = ",\\; ".join(f"x_{i+1} = {_latex(r)}" for i, r in enumerate(roots))
        return Problem(
            topic="quadratic",
            prompt="Решите уравнение",
            formula_latex=f"{_latex(eq)} = 0",
            answer_latex=ans,
            params=("q", difficulty, a, b, c),
        )

    eq = sp.expand(a * (x - r1) * (x - r2))
    roots = sorted(set(sp.solve(sp.Eq(eq, 0), x)))
    ans = ",\\; ".join(f"x_{i+1} = {_latex(r)}" for i, r in enumerate(roots))
    return Problem(
        topic="quadratic",
        prompt="Решите уравнение",
        formula_latex=f"{_latex(eq)} = 0",
        answer_latex=ans,
        params=("q", difficulty, a, r1, r2),
    )


TOPICS = {
    "derivative": ("Производная", gen_derivative),
    "integral": ("Интеграл", gen_integral),
    "limit": ("Пределы", gen_limit),
    "quadratic": ("Квадратные уравнения", gen_quadratic),
}

DIFFICULTY_NAMES = {1: "базовый", 2: "средний", 3: "повышенный"}
