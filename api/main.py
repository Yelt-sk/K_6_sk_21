"""Веб-приложение «Ассистент преподавателя математики».

Запуск:  uvicorn api.main:app --port 8000
UI:      http://localhost:8000

Проверка устроена как пакет (job) из работ (work); работа — 1+ фото.
Очередь — asyncio внутри процесса, воркеров CHECK_CONCURRENCY (по умолч. 1).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from api import storage
from core.generation import (DIFFICULTY_NAMES, TOPICS, build_variants,
                             render_answers_pdf, render_paper_pdf)
from core.grading import compare_answers, grade_work, grade_work_auto
from core.grading.grader import CONF_HIGH, VERDICT_TEXT, Verdict
from core.preprocessing import prepare_photo
from core.recognition import RecognitionError, recognize_work

load_dotenv()
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("api")

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "out"
KEYS_DIR = ROOT / "data" / "answer_keys"
OUT_DIR.mkdir(exist_ok=True)
KEYS_DIR.mkdir(parents=True, exist_ok=True)

_queue: asyncio.Queue = asyncio.Queue()


# ------------------------------------------------------------ обработка работы

def _report_payload(work_id: str, mode: str, backend: str, report) -> dict:
    return {
        "id": work_id,
        "mode": mode,
        "backend": backend,
        "score": report.score,
        "max_score": report.max_score,
        "confidence": report.confidence,
        "needs_review": report.needs_review,
        "photo_warnings": report.photo_warnings,
        "results": [
            {
                "num": r.num,
                "verdict": r.verdict.value,
                "student_answer": r.student_answer,
                "original_answer": None,
                "key_answer": r.key_answer,
                "key_source": r.key_source,
                "points": r.points,
                "max_points": r.max_points,
                "comment": r.comment,
                "confidence": r.confidence,
                "risk_reasons": r.risk_reasons,
                "steps": r.steps,
                "steps_analysis": getattr(r, "steps_analysis", None),
                "error_box": getattr(r, "error_box", None),
                "page": getattr(r, "page", 1),
                "manual": False,
            }
            for r in report.results
        ],
    }


def _process_work_sync(images: list[bytes], answer_key: dict | None,
                       double_check: bool) -> tuple[str, str, object]:
    """Распознавание + проверка одной работы (в thread-пуле)."""
    prepared, quality = [], None
    for img in images:
        p, q = prepare_photo(img)
        prepared.append(p)
        if quality is None or q.get("penalty", 0) > quality.get("penalty", 0):
            quality = q  # худшая страница определяет предупреждения

    tasks, backend = recognize_work(prepared)
    second = None
    if double_check:
        second, _ = recognize_work(prepared)
        backend = f"{backend} ×2"

    if answer_key is None:
        mode = "auto"
        report = grade_work_auto(tasks, photo_quality=quality, second_pass=second)
    else:
        mode = "key"
        report = grade_work(tasks, answer_key, photo_quality=quality,
                            second_pass=second)
    # шаги, разбор ошибок и локализация — в результаты для UI
    from core.grading.steps import analyze_steps

    rec_by_num = {t["num"]: t for t in tasks}
    for r in report.results:
        rec = rec_by_num.get(r.num, {})
        r.steps = rec.get("steps_latex", [])
        r.steps_analysis = analyze_steps(r.steps)
        r.error_box = rec.get("error_box")
        r.page = rec.get("page", 1)
    return mode, backend, report


async def _worker():
    while True:
        work_id, images, answer_key, double_check, job_id = await _queue.get()
        storage.set_work_status(work_id, "processing")
        try:
            mode, backend, report = await asyncio.to_thread(
                _process_work_sync, images, answer_key, double_check)
            payload = _report_payload(work_id, mode, backend, report)
            storage.finish_work(
                work_id, backend=backend, score=report.score,
                max_score=report.max_score, confidence=report.confidence,
                needs_review=report.needs_review, report=payload)
        except Exception as e:  # ошибка одной работы не валит пакет
            log.exception("Работа %s не проверилась", work_id)
            storage.set_work_status(work_id, "error", str(e))
        finally:
            if job_id:
                storage.bump_job(job_id)
            _queue.task_done()


@asynccontextmanager
async def lifespan(app: FastAPI):
    n = max(1, int(os.getenv("CHECK_CONCURRENCY", "1")))
    workers = [asyncio.create_task(_worker()) for _ in range(n)]
    log.info("Очередь проверки: %d воркер(ов)", n)
    yield
    for w in workers:
        w.cancel()


app = FastAPI(title="Ассистент преподавателя математики", lifespan=lifespan)


@app.get("/api/topics")
def topics():
    return {
        "topics": [{"key": k, "name": v[0]} for k, v in TOPICS.items()],
        "difficulties": [{"level": k, "name": v} for k, v in DIFFICULTY_NAMES.items()],
    }


# ------------------------------------------------------- генерация контрольной

@app.post("/api/generate")
async def generate(payload: dict):
    topic = payload.get("topic", "integral")
    difficulty = int(payload.get("difficulty", 2))
    n_variants = min(int(payload.get("n_variants", 4)), 30)
    n_problems = min(int(payload.get("n_problems", 5)), 10)
    title = (payload.get("title") or "Контрольная работа").strip()[:80]
    if topic not in TOPICS:
        raise HTTPException(400, f"Неизвестная тема: {topic}")

    def _do():
        job = uuid.uuid4().hex[:8]
        job_dir = OUT_DIR / job
        variants = build_variants(topic, difficulty, n_variants, n_problems)
        render_paper_pdf(variants, topic, difficulty, job_dir / "variants.pdf", title)
        render_answers_pdf(variants, topic, difficulty, job_dir / "answers.pdf", title)
        key = {
            "title": title, "topic": topic, "difficulty": difficulty,
            "variants": {
                str(v.number): {"tasks": [
                    {"num": i, "answer": p.answer_latex, "points": 1}
                    for i, p in enumerate(v.problems, 1)]}
                for v in variants
            },
        }
        (KEYS_DIR / f"{job}.json").write_text(
            json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
        return job

    job = await asyncio.to_thread(_do)
    return {
        "job": job,
        "variants_pdf": f"/files/{job}/variants.pdf",
        "answers_pdf": f"/files/{job}/answers.pdf",
        "key_id": job,
    }


@app.get("/files/{job}/{name}")
def files(job: str, name: str):
    if not re.fullmatch(r"[0-9a-f]{8}", job) or name not in ("variants.pdf", "answers.pdf"):
        raise HTTPException(404)
    path = OUT_DIR / job / name
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path, media_type="application/pdf", filename=f"{job}_{name}")


# ------------------------------------------------------------ ключи и пакеты

def _parse_key_text(text: str) -> dict:
    """Ключ из textarea: строки вида «1) ответ», «2. ответ» или просто по строке."""
    tasks = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(\d+)\s*[).:\-]\s*(.+)$", line)
        if m:
            tasks.append({"num": int(m.group(1)), "answer": m.group(2).strip(), "points": 1})
        else:
            tasks.append({"num": len(tasks) + 1, "answer": line, "points": 1})
    if not tasks:
        raise HTTPException(400, "Пустой ключ ответов")
    return {"tasks": tasks}


def _resolve_key(key_text: str, key_id: str, variant: str) -> dict | None:
    """Ключ преподавателя или None — режим «без ключа»."""
    if key_text.strip():
        return _parse_key_text(key_text)
    if key_id.strip():
        key_path = KEYS_DIR / f"{key_id.strip()}.json"
        if not key_path.exists():
            raise HTTPException(404, f"Ключ {key_id} не найден")
        stored = json.loads(key_path.read_text(encoding="utf-8"))
        v = variant.strip() or "1"
        if v not in stored["variants"]:
            raise HTTPException(400, f"В ключе {key_id} нет варианта {v}")
        return stored["variants"][v]
    return None


@app.post("/api/jobs")
async def create_job(
    photos: list[UploadFile] = File(...),
    manifest: str = Form("{}"),
    group: str = Form(""),
    key_text: str = Form(""),
    key_id: str = Form(""),
    variant: str = Form(""),
    double_check: str = Form(""),
    save_photos: str = Form("1"),
):
    """Пакет проверки. manifest: {"works": [{"files": ["a.jpg"], "student": ""}]}.
    Без manifest каждый файл — отдельная работа. Пустой ключ = режим «без ключа»."""
    answer_key = _resolve_key(key_text, key_id, variant)

    by_name: dict[str, bytes] = {}
    for up in photos:
        data = await up.read()
        if len(data) > 15 * 1024 * 1024:
            raise HTTPException(400, f"{up.filename}: файл больше 15 МБ")
        by_name[up.filename] = data
    if not by_name:
        raise HTTPException(400, "Не загружено ни одного фото")

    try:
        man = json.loads(manifest or "{}")
    except json.JSONDecodeError:
        raise HTTPException(400, "manifest: некорректный JSON")
    works_def = man.get("works") or [
        {"files": [name], "student": ""} for name in by_name
    ]

    job_id = storage.create_job(group, total=len(works_def))
    created = []
    for wd in works_def:
        files_ = [f for f in wd.get("files", []) if f in by_name]
        if not files_:
            continue
        images = [by_name[f] for f in files_]
        work_id = storage.create_work(
            job_id=job_id, grp=group, student=wd.get("student", ""),
            mode="key" if answer_key else "auto",
            photos=[f"{i}.jpg" for i in range(len(images))])
        if save_photos.strip() != "0":
            for i, img in enumerate(images):
                storage.save_photo(work_id, i, img)
        await _queue.put((work_id, images, answer_key,
                          bool(double_check.strip()), job_id))
        created.append(work_id)
    if not created:
        raise HTTPException(400, "manifest не ссылается ни на один загруженный файл")
    return {"job": job_id, "works": created, "total": len(created),
            "mode": "key" if answer_key else "auto"}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = storage.get_job(job_id)
    if job is None:
        raise HTTPException(404, "Пакет не найден")
    return job


# ------------------------------------------------------------------- история

@app.get("/api/history")
def history(group: str | None = None):
    return {"checks": storage.list_works(group)}


@app.get("/api/groups")
def groups():
    return {"groups": storage.list_groups()}


@app.get("/api/works/{work_id}")
def work_get(work_id: str):
    work = storage.get_work(work_id)
    if work is None:
        raise HTTPException(404, "Работа не найдена")
    return work


@app.delete("/api/works/{work_id}")
def work_delete(work_id: str):
    if not storage.delete_work(work_id):
        raise HTTPException(404, "Работа не найдена")
    return {"ok": True}


@app.get("/api/works/{work_id}/photos/{name}")
def work_photo(work_id: str, name: str):
    path = storage.photo_path(work_id, name)
    if path is None:
        raise HTTPException(404, "Фото не сохранено")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/works/{work_id}/student.pdf")
async def student_pdf(work_id: str):
    """Отчёт для студента (С9): вердикты и правильные ответы, без внутренней кухни."""
    work = storage.get_work(work_id)
    if work is None:
        raise HTTPException(404, "Работа не найдена")
    if work.get("status") != "done":
        raise HTTPException(400, "Работа ещё не проверена")

    from core.reporting import render_student_pdf

    out = OUT_DIR / "student_reports" / f"{work_id}.pdf"
    await asyncio.to_thread(render_student_pdf, work, out)
    fname = f"отчёт_{(work.get('student') or work_id).replace(' ', '_')}.pdf"
    return FileResponse(out, media_type="application/pdf", filename=fname)


@app.get("/api/export.pdf")
async def export_pdf(group: str | None = None):
    """Сводный PDF-отчёт по классу: строка на работу, средний результат."""
    works = []
    for w in storage.list_works(group, limit=10000):
        if w["status"] != "done":
            continue
        full = storage.get_work(w["id"])
        works.append({**w, "report": full.get("report", {})})
    if not works:
        raise HTTPException(404, "Нет завершённых работ для отчёта")

    from core.reporting import render_group_pdf

    safe = re.sub(r"[^\w\-]", "_", group or "все")
    out = OUT_DIR / "group_reports" / f"{safe}.pdf"
    await asyncio.to_thread(render_group_pdf, works, group or "", out)
    fname = f"отчёт_{group or 'все_классы'}.pdf"
    return FileResponse(out, media_type="application/pdf",
                        headers={"Content-Disposition":
                                 f"attachment; filename*=UTF-8''{quote(fname)}"})


_VERDICT_MARK = {"correct": "✓", "incorrect": "✗", "uncertain": "?",
                 "unreadable": "?", "missing": "—"}


@app.get("/api/export.csv")
def export_csv(group: str | None = None):
    """Ведомость (С10): все проверенные работы одной таблицей.
    UTF-8 BOM + «;» — чтобы русский Excel открыл без танцев."""
    rows = [["Дата", "Группа", "Ученик", "Балл", "Из", "Процент",
             "Уверенность %", "Требует внимания", "Режим", "Задания"]]
    for w in storage.list_works(group, limit=10000):
        if w["status"] != "done":
            continue
        full = storage.get_work(w["id"])
        results = (full.get("report") or {}).get("results", [])
        tasks_s = " ".join(
            f"{r['num']}{_VERDICT_MARK.get(r['verdict'], '?')}" for r in results)
        try:
            date_s = datetime.fromisoformat(w["created"]).strftime("%d.%m.%Y %H:%M")
        except ValueError:
            date_s = w["created"]
        pct = round(100 * w["score"] / w["max_score"]) if w["max_score"] else 0
        rows.append([date_s, w["grp"], w["student"], str(w["score"]),
                     str(w["max_score"]), f"{pct}%", str(w["confidence"]),
                     "да" if w["needs_review"] else "нет",
                     "без ключа" if w["mode"] == "auto" else "по ключу", tasks_s])

    def cell(v: str) -> str:
        v = (v or "").replace('"', '""')
        return f'"{v}"' if any(ch in v for ch in ';"\n') else v

    bom = "﻿"  # чтобы Excel понял UTF-8
    csv_text = bom + "\r\n".join(";".join(cell(c) for c in row) for row in rows)
    fname = f"ведомость_{group}.csv" if group else "ведомость.csv"
    return Response(csv_text, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition":
                             f"attachment; filename*=UTF-8''{quote(fname)}"})


# ------------------------------------------------ правки преподавателя (С6/С7)

def _recount(report: dict) -> None:
    """Пересчёт итогов работы после правки задания."""
    results = report["results"]
    report["score"] = sum(r["points"] for r in results)
    graded = [r["confidence"] for r in results if r["verdict"] != "missing"]
    report["confidence"] = min(graded) if graded else 0
    report["needs_review"] = any(
        not r.get("manual") and (
            r["confidence"] < CONF_HIGH or r["verdict"] in ("uncertain", "unreadable"))
        for r in results)


@app.patch("/api/works/{work_id}/tasks/{num}")
def work_task_patch(work_id: str, num: int, patch: dict):
    """Правки преподавателя:
    {"verdict": "correct"|"incorrect", "points": n} — ручной вердикт (С6);
    {"corrected_answer": "..."} — исправленное распознавание + пересверка (С7).
    """
    work = storage.get_work(work_id)
    if work is None:
        raise HTTPException(404, "Работа не найдена")
    report = work["report"]
    result = next((r for r in report.get("results", []) if r["num"] == num), None)
    if result is None:
        raise HTTPException(404, f"В работе нет задания {num}")

    if "corrected_answer" in patch:  # С7: исправили распознанный ответ
        corrected = str(patch["corrected_answer"]).strip()
        if not corrected:
            raise HTTPException(400, "Пустой исправленный ответ")
        if result.get("original_answer") is None:
            result["original_answer"] = result["student_answer"]
        result["student_answer"] = corrected
        key_answer = result.get("key_answer") or ""
        ok = compare_answers(corrected, key_answer) if key_answer else None
        if ok is None:
            result["verdict"] = Verdict.UNCERTAIN.value
            result["points"] = 0
            result["confidence"] = 50
            result["risk_reasons"] = ["исправленный ответ не удалось сверить с эталоном"]
        else:
            result["verdict"] = (Verdict.CORRECT if ok else Verdict.INCORRECT).value
            result["points"] = result["max_points"] if ok else 0
            result["confidence"] = 95
            result["risk_reasons"] = ["ответ исправлен преподавателем, сверка символьная"]
        result["manual"] = True

    if "verdict" in patch:  # С6: ручной вердикт
        v = str(patch["verdict"])
        if v not in ("correct", "incorrect"):
            raise HTTPException(400, "verdict: correct | incorrect")
        result["verdict"] = v
        default_pts = result["max_points"] if v == "correct" else 0
        result["points"] = max(0, min(int(patch.get("points", default_pts)),
                                      result["max_points"]))
        result["confidence"] = 100
        result["risk_reasons"] = ["вердикт установлен преподавателем"]
        result["manual"] = True
    elif "points" in patch and "corrected_answer" not in patch:
        result["points"] = max(0, min(int(patch["points"]), result["max_points"]))
        result["confidence"] = 100
        result["manual"] = True

    if not result.get("manual"):
        raise HTTPException(400, "Нечего применять: ожидаю verdict/points/corrected_answer")

    _recount(report)
    storage.update_work_report(
        work_id, report=report, score=report["score"],
        confidence=report["confidence"], needs_review=report["needs_review"])
    return {"ok": True, "result": result, "score": report["score"],
            "max_score": report["max_score"], "confidence": report["confidence"],
            "needs_review": report["needs_review"]}


# статика в конце, чтобы не перекрывать /api и /files
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
