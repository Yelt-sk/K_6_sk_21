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
                if r.get("comment"):
                    fig.text(0.105, y, f"Комментарий: {r['comment'][:110]}",
                             fontsize=10, color="#555555")
                    y -= 0.032
                y -= 0.020

            fig.text(0.5, 0.045,
                     "Проверено автоматически системой «Дилемматор». "
                     "Задания с пометкой «проверяется преподавателем» будут "
                     "оценены вручную.",
                     ha="center", fontsize=8, color="#888888")
            if len(pages) > 1:
                fig.text(0.93, 0.045, f"стр. {page_no}/{len(pages)}",
                         fontsize=8, color="#888888")
            pdf.savefig(fig)
            plt.close(fig)
    return out_path
