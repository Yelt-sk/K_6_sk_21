"""Отчёт для студента: PDF с результатами проверки его работы.

Показываем только то, что полезно студенту: вердикты, его ответы, правильные
ответы для неверных заданий, комментарии. Внутреннюю кухню (уверенность
распознавания, источники эталонов) не показываем; сомнительные задания
помечаем «проверяется преподавателем».
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from core.generation.pdf import _A4, _math

_VERDICT = {
    "correct": ("✓", "верно", "#1a8f4c"),
    "incorrect": ("✗", "неверно", "#c92f2f"),
    "uncertain": ("?", "проверяется преподавателем", "#b8860b"),
    "unreadable": ("?", "проверяется преподавателем", "#b8860b"),
    "missing": ("—", "нет решения", "#66707f"),
}

_TASKS_PER_PAGE = 6


def render_student_pdf(work: dict, out_path: str | Path) -> Path:
    """work — словарь из storage.get_work (с полем report)."""
    report = work.get("report", {})
    results = report.get("results", [])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    created = work.get("created", "")
    try:
        date_s = datetime.fromisoformat(created).strftime("%d.%m.%Y")
    except ValueError:
        date_s = ""
    student = work.get("student") or "________________"
    grp = work.get("grp") or ""

    pages = [results[i:i + _TASKS_PER_PAGE]
             for i in range(0, len(results), _TASKS_PER_PAGE)] or [[]]

    with PdfPages(out_path) as pdf:
        for page_no, chunk in enumerate(pages, 1):
            fig = plt.figure(figsize=_A4)
            fig.text(0.5, 0.955, "Результат проверки работы",
                     ha="center", fontsize=15, fontweight="bold")
            fig.text(0.5, 0.928,
                     f"{student}{' · ' + grp if grp else ''}"
                     f"{' · ' + date_s if date_s else ''}",
                     ha="center", fontsize=10, color="#444444")
            if page_no == 1:
                score = report.get("score", 0)
                max_score = report.get("max_score", 0)
                fig.text(0.5, 0.895, f"Итог: {score} из {max_score} баллов",
                         ha="center", fontsize=13, fontweight="bold")

            y = 0.845 if page_no == 1 else 0.885
            for r in chunk:
                mark, text, color = _VERDICT.get(r.get("verdict", "missing"),
                                                 _VERDICT["missing"])
                pts = f" ({r.get('points', 0)}/{r.get('max_points', 1)})"
                fig.text(0.07, y, f"{mark}", fontsize=13, color=color,
                         fontweight="bold")
                fig.text(0.105, y, f"Задание {r.get('num')}: {text}{pts}",
                         fontsize=12, fontweight="bold")
                y -= 0.032
                if r.get("student_answer"):
                    fig.text(0.105, y, "Ваш ответ:", fontsize=10, color="#555555")
                    fig.text(0.23, y, _math(r["student_answer"]), fontsize=11)
                    y -= 0.032
                if r.get("verdict") == "incorrect" and r.get("key_answer"):
                    fig.text(0.105, y, "Правильный ответ:", fontsize=10,
                             color="#555555")
                    fig.text(0.28, y, _math(r["key_answer"]), fontsize=11)
                    y -= 0.032
                sa = r.get("steps_analysis") or {}
                if r.get("verdict") == "incorrect" and sa.get("error_at") is not None:
                    fig.text(0.105, y,
                             f"Ошибка появляется на шаге {sa['error_at'] + 2} "
                             "решения — проверь этот переход.",
                             fontsize=10, color="#c92f2f")
                    y -= 0.032
                if r.get("comment"):
                    fig.text(0.105, y, f"Комментарий: {r['comment'][:110]}",
                             fontsize=10, color="#555555")
                    y -= 0.032
                y -= 0.020

            fig.text(0.5, 0.045,
                     "Проверено автоматически системой «Диллематор». "
                     "Задания с пометкой «проверяется преподавателем» будут "
                     "оценены вручную.",
                     ha="center", fontsize=8, color="#888888")
            if len(pages) > 1:
                fig.text(0.93, 0.045, f"стр. {page_no}/{len(pages)}",
                         fontsize=8, color="#888888")
            pdf.savefig(fig)
            plt.close(fig)
    return out_path


_ROWS_PER_PAGE = 22
_MARK = {"correct": "✓", "incorrect": "✗", "uncertain": "?",
         "unreadable": "?", "missing": "—"}


def render_group_pdf(works: list[dict], group: str,
                     out_path: str | Path) -> Path:
    """Сводный отчёт по классу: строка на работу + итоги сверху.

    works — завершённые работы из storage (сводки + report для вердиктов).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total = len(works)
    avg = (sum(100 * w["score"] / w["max_score"] for w in works if w["max_score"])
           / max(1, sum(1 for w in works if w["max_score"])))
    flagged = sum(1 for w in works if w.get("needs_review"))

    pages = [works[i:i + _ROWS_PER_PAGE]
             for i in range(0, len(works), _ROWS_PER_PAGE)] or [[]]
    cols = [(0.06, "Ученик"), (0.34, "Дата"), (0.50, "Балл"), (0.59, "%"),
            (0.66, "Задания"), (0.90, "Внимание")]

    with PdfPages(out_path) as pdf:
        for page_no, chunk in enumerate(pages, 1):
            fig = plt.figure(figsize=_A4)
            fig.text(0.5, 0.955, f"Отчёт по классу: {group or 'все классы'}",
                     ha="center", fontsize=15, fontweight="bold")
            fig.text(0.5, 0.928, datetime.now().strftime("%d.%m.%Y"),
                     ha="center", fontsize=10, color="#444444")
            if page_no == 1:
                fig.text(0.5, 0.895,
                         f"Работ: {total} · Средний результат: {avg:.0f}% · "
                         f"Требуют внимания: {flagged}",
                         ha="center", fontsize=11)

            y = 0.855 if page_no == 1 else 0.895
            for cx, title in cols:
                fig.text(cx, y, title, fontsize=9, color="#66707f",
                         fontweight="bold")
            y -= 0.012
            fig.add_artist(plt.Line2D([0.05, 0.95], [y, y], color="#cccccc",
                                      linewidth=0.6, transform=fig.transFigure))
            y -= 0.022

            for w in chunk:
                try:
                    date_s = datetime.fromisoformat(w["created"]).strftime("%d.%m %H:%M")
                except ValueError:
                    date_s = ""
                pct = round(100 * w["score"] / w["max_score"]) if w["max_score"] else 0
                marks = " ".join(
                    f"{r['num']}{_MARK.get(r['verdict'], '?')}"
                    for r in (w.get("report") or {}).get("results", []))[:38]
                fig.text(0.06, y, (w.get("student") or "без имени")[:24], fontsize=9)
                fig.text(0.34, y, date_s, fontsize=9)
                fig.text(0.50, y, f"{w['score']}/{w['max_score']}", fontsize=9)
                fig.text(0.59, y, f"{pct}%", fontsize=9)
                fig.text(0.66, y, marks, fontsize=8)
                if w.get("needs_review"):
                    fig.text(0.90, y, "да", fontsize=9, color="#b8860b",
                             fontweight="bold")
                y -= 0.030

            fig.text(0.5, 0.045,
                     "Сформировано системой «Диллематор» · ✓ верно · ✗ неверно · "
                     "? проверить вручную · — нет решения",
                     ha="center", fontsize=8, color="#888888")
            if len(pages) > 1:
                fig.text(0.93, 0.045, f"стр. {page_no}/{len(pages)}",
                         fontsize=8, color="#888888")
            pdf.savefig(fig)
            plt.close(fig)
    return out_path
