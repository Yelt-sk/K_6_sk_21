"""Рендер PDF без установки TeX: matplotlib mathtext (подмножество LaTeX).

Выход: файл с вариантами и отдельный файл с ответами для преподавателя.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.mathtext import MathTextParser

from .generators import DIFFICULTY_NAMES, TOPICS
from .paper import Variant

_A4 = (8.27, 11.69)
_parser = MathTextParser("agg")


def _math(ltx: str) -> str:
    """Формула для mathtext; при непарсибельном LaTeX — отдаём как текст."""
    candidate = f"${ltx}$"
    try:
        _parser.parse(candidate, dpi=72, prop=None)
        return candidate
    except Exception:
        return ltx


def _new_page(title: str, subtitle: str):
    fig = plt.figure(figsize=_A4)
    fig.text(0.5, 0.955, title, ha="center", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.928, subtitle, ha="center", fontsize=10, color="#444444")
    return fig


def _page_meta(topic: str, difficulty: int) -> str:
    topic_name = TOPICS[topic][0]
    return f"Тема: {topic_name} · Сложность: {DIFFICULTY_NAMES[difficulty]}"


def render_paper_pdf(
    variants: list[Variant],
    topic: str,
    difficulty: int,
    out_path: str | Path,
    course_title: str = "Контрольная работа",
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_path) as pdf:
        for v in variants:
            fig = _new_page(f"{course_title} — Вариант {v.number}", _page_meta(topic, difficulty))
            fig.text(0.08, 0.90, "ФИО: ______________________________    Группа: __________",
                     fontsize=10)
            y = 0.84
            for i, p in enumerate(v.problems, 1):
                fig.text(0.08, y, f"{i}. {p.prompt}:", fontsize=11)
                fig.text(0.13, y - 0.045, _math(p.formula_latex), fontsize=13)
                y -= 0.135  # место под решение
            pdf.savefig(fig)
            plt.close(fig)
    return out_path


def render_answers_pdf(
    variants: list[Variant],
    topic: str,
    difficulty: int,
    out_path: str | Path,
    course_title: str = "Контрольная работа",
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_path) as pdf:
        for v in variants:
            fig = _new_page(f"{course_title} — ОТВЕТЫ, вариант {v.number}",
                            _page_meta(topic, difficulty) + " · только для преподавателя")
            y = 0.86
            for i, p in enumerate(v.problems, 1):
                fig.text(0.08, y, f"{i}.", fontsize=11, fontweight="bold")
                fig.text(0.12, y, _math(p.formula_latex), fontsize=11, color="#555555")
                fig.text(0.14, y - 0.038, _math(p.answer_latex), fontsize=12)
                y -= 0.095
            pdf.savefig(fig)
            plt.close(fig)
    return out_path
