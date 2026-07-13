"""Параметризованные генераторы задач.

Каждый генератор сэмплирует параметры через random.Random, строит выражение
в SymPy и получает эталонный ответ символьно — ответ корректен по построению.
LaTeX держим в подмножестве, которое умеет рендерить matplotlib mathtext
(без \\operatorname, \\text, \\begin{...}; обратные тригонометрические —
в стиле \\arctan).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import sympy as sp

x = sp.Symbol("x")

_LTX = dict(ln_notation=True, inv_trig_style="full")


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
        kind = rng.choice(["poly", "poly", "sqrt", "invx"])
        if kind == "poly":
            a, b, c = _nz(rng, -7, 7), _nz(rng, -9, 9), rng.randint(-9, 9)
            n = rng.randint(2, 4)
            f = a * x**n + b * x + c
        elif kind == "sqrt":
            a, b = _nz(rng, 1, 6), _nz(rng, -9, 9)
            f = a * sp.sqrt(x) + b * x
        else:
            a, b = _nz(rng, 1, 8), _nz(rng, -7, 7)
            f = sp.Rational(a) / x + b * x
    elif difficulty == 2:
        kind = rng.choice(["prod_trig", "chain_pow", "sqrt_chain", "quot_poly"])
        a, b = _nz(rng, -5, 5), _nz(rng, 1, 4)
        if kind == "prod_trig":
            trig = rng.choice([sp.sin, sp.cos, sp.exp])
            f = a * x**rng.randint(1, 3) * trig(b * x)
        elif kind == "chain_pow":
            f = (a * x + _nz(rng, -6, 6)) ** rng.randint(3, 5)
        elif kind == "sqrt_chain":
            f = sp.sqrt(abs(a) * x**2 + _nz(rng, 1, 9))
        else:
            f = (a * x + _nz(rng, -5, 5)) / (x**2 + _nz(rng, 1, 6))
    else:
        a, b = _nz(rng, 1, 5), _nz(rng, 1, 6)
        kind = rng.choice(["quot_trig", "ln_poly", "exp_trig", "xlnx",
                           "tan", "ln_sin", "quot"])
        if kind == "quot_trig":
            f = sp.sin(a * x) / (x**2 + b)
        elif kind == "ln_poly":
            f = sp.ln(a * x**2 + _nz(rng, 1, 6) * x + b + 8)  # аргумент > 0
        elif kind == "exp_trig":
            f = sp.exp(sp.sin(a * x))
        elif kind == "xlnx":
            f = x**rng.randint(2, 3) * sp.ln(x)
        elif kind == "tan":
            f = sp.tan(a * x) + b * x
        elif kind == "ln_sin":
            f = sp.ln(sp.sin(a * x) + 2)  # аргумент > 0
        else:
            f = (a * x**2 + b) / (x**2 + _nz(rng, 1, 5))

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
        kind = rng.choice(["poly", "poly", "invx2", "sqrt"])
        if kind == "poly":
            a, b = _nz(rng, -6, 6), _nz(rng, -9, 9)
            f = a * x**rng.randint(1, 3) + b
        elif kind == "invx2":
            a, b = _nz(rng, 1, 8), _nz(rng, -6, 6)
            f = sp.Rational(a) / x**2 + b
        else:
            a, b = _nz(rng, 1, 6), _nz(rng, -6, 6)
            f = a * sp.sqrt(x) + b
    elif difficulty == 2:
        a = _nz(rng, 1, 5)
        f = rng.choice([
            sp.sin(a * x),
            sp.cos(a * x),
            sp.exp(a * x),
            (x + _nz(rng, 1, 6)) ** rng.randint(2, 4),
            x * (x**2 + _nz(rng, 1, 6)) ** rng.randint(2, 3),   # подстановка
            sp.Rational(_nz(rng, 1, 6)) / x,                     # табличный ln
        ])
    else:
        a, b = _nz(rng, 1, 4), _nz(rng, 1, 5)
        f = rng.choice([
            x * sp.exp(a * x),               # по частям
            x * sp.sin(a * x),               # по частям
            x**2 * sp.exp(a * x),            # дважды по частям
            sp.ln(x),                        # по частям
            x * sp.ln(x),                    # по частям
            sp.sin(a * x) * sp.cos(b * x),   # произведение в сумму
            1 / (a * x + _nz(rng, 1, 8)),
            x / (x**2 + _nz(rng, 1, 9)),
            1 / (x**2 + a**2),               # арктангенс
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
        scale = rng.choice([1, 1, _nz(rng, 2, 3)])
        num = sp.expand(scale * (x - r1) * (x - r2))
        den = x - r1
        ans = sp.limit(sp.cancel(num / den), x, r1)
        return Problem(
            topic="limit",
            prompt="Вычислите предел",
            formula_latex=(rf"\lim_{{x \to {r1}}} "
                           rf"\frac{{{_latex(num)}}}{{{_latex(den)}}}"),
            answer_latex=_latex(ans),
            params=("l", difficulty, r1, r2, scale),
        )
    else:
        a, b = _nz(rng, 1, 6), _nz(rng, 1, 6)
        kind = rng.choice(["sinx", "inf", "second", "conj", "one_cos"])
        if kind == "sinx":
            f = sp.sin(a * x) / (b * x)
            point = sp.Integer(0)
        elif kind == "inf":
            c, d = _nz(rng, 1, 7), _nz(rng, 1, 7)
            f = (a * x**2 + c) / (b * x**2 + d * x)
            point = sp.oo
        elif kind == "second":                     # второй замечательный
            f = (1 + sp.Rational(a) / x) ** (b * x)
            point = sp.oo
        elif kind == "conj":                       # сопряжённое выражение
            f = sp.sqrt(x**2 + a * x) - x
            point = sp.oo
        else:                                      # (1 - cos ax)/x^2
            f = (1 - sp.cos(a * x)) / x**2
            point = sp.Integer(0)

    ans = sp.limit(f, x, point)
    point_ltx = r"\infty" if point == sp.oo else _latex(point)
    return Problem(
        topic="limit",
        prompt="Вычислите предел",
        formula_latex=rf"\lim_{{x \to {point_ltx}}} {_latex(f)}",
        answer_latex=_latex(ans),
        params=("l", difficulty, sp.srepr(f), str(point)),
    )


# -------------------------------------------------------------------- уравнения

def _roots_latex(roots) -> str:
    return ",\\; ".join(f"x_{i+1} = {_latex(r)}"
                        for i, r in enumerate(roots))


def gen_quadratic(rng: random.Random, difficulty: int) -> Problem:
    if difficulty <= 1:
        r1, r2 = rng.randint(-6, 6), rng.randint(-6, 6)
        while r1 == r2 == 0:  # вырожденное x^2 = 0 не предлагаем
            r2 = rng.randint(-6, 6)
        eq = sp.expand((x - r1) * (x - r2))
        params = ("q", difficulty, 1, r1, r2)
    elif difficulty == 2:
        r1, r2 = rng.randint(-9, 9), rng.randint(-9, 9)
        while r1 == r2 == 0:
            r2 = rng.randint(-9, 9)
        a = _nz(rng, 2, 3)
        eq = sp.expand(a * (x - r1) * (x - r2))
        params = ("q", difficulty, a, r1, r2)
    else:
        kind = rng.choice(["irrational", "biquadratic"])
        if kind == "biquadratic":
            # x^4 - (r1^2 + r2^2) x^2 + (r1 r2)^2 = 0 -> корни ±r1, ±r2
            r1 = rng.randint(1, 4)
            r2 = rng.randint(r1 + 1, 6)
            eq = sp.expand((x**2 - r1**2) * (x**2 - r2**2))
            params = ("q", difficulty, "bi", r1, r2)
        else:
            while True:
                a, b, c = _nz(rng, 1, 4), _nz(rng, -9, 9), _nz(rng, -9, 9)
                disc = b * b - 4 * a * c
                if disc > 0 and sp.sqrt(disc) != int(sp.sqrt(disc)):
                    break
            eq = sp.expand(a * x**2 + b * x + c)
            params = ("q", difficulty, a, b, c)

    roots = sorted(set(sp.solve(sp.Eq(eq, 0), x)), key=lambda r: sp.re(r))
    return Problem(
        topic="quadratic",
        prompt="Решите уравнение",
        formula_latex=f"{_latex(eq)} = 0",
        answer_latex=_roots_latex(roots),
        params=params,
    )


TOPICS = {
    "derivative": ("Производная", gen_derivative),
    "integral": ("Интеграл", gen_integral),
    "limit": ("Пределы", gen_limit),
    "quadratic": ("Уравнения", gen_quadratic),
}

DIFFICULTY_NAMES = {1: "базовый", 2: "средний", 3: "повышенный"}
