"""Веб-приложение «Ассистент преподавателя математики».

Запуск:  uvicorn api.main:app --reload
UI:      http://localhost:8000
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from core.generation import (DIFFICULTY_NAMES, TOPICS, build_variants,
                             render_answers_pdf, render_paper_pdf)
from core.grading import grade_work
from core.preprocessing import prepare_photo
from core.recognition import RecognitionError, recognize_work

load_dotenv()
logging.basicConfig(level=logging.INFO)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "out"
KEYS_DIR = ROOT / "data" / "answer_keys"
OUT_DIR.mkdir(exist_ok=True)
KEYS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Ассистент преподавателя математики")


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
        # ключ ответов — сразу пригоден для проверки работ по этой КР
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


# ----------------------------------------------------------- проверка работы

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


@app.post("/api/check")
async def check(
    photo: UploadFile = File(...),
    key_text: str = Form(""),
    key_id: str = Form(""),
    variant: str = Form(""),
):
    if key_text.strip():
        answer_key = _parse_key_text(key_text)
    elif key_id.strip():
        key_path = KEYS_DIR / f"{key_id.strip()}.json"
        if not key_path.exists():
            raise HTTPException(404, f"Ключ {key_id} не найден")
        stored = json.loads(key_path.read_text(encoding="utf-8"))
        v = variant.strip() or "1"
        if v not in stored["variants"]:
            raise HTTPException(400, f"В ключе {key_id} нет варианта {v}")
        answer_key = stored["variants"][v]
    else:
        raise HTTPException(400, "Укажите ключ ответов (текстом или key_id + вариант)")

    raw = await photo.read()
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(400, "Файл больше 15 МБ")

    def _do():
        prepared = prepare_photo(raw)
        tasks, backend = recognize_work(prepared)
        report = grade_work(tasks, answer_key)
        return tasks, backend, report

    try:
        tasks, backend, report = await asyncio.to_thread(_do)
    except RecognitionError as e:
        raise HTTPException(503, str(e))

    return {
        "backend": backend,
        "score": report.score,
        "max_score": report.max_score,
        "needs_review": report.needs_review,
        "results": [
            {
                "num": r.num,
                "verdict": r.verdict.value,
                "student_answer": r.student_answer,
                "key_answer": r.key_answer,
                "points": r.points,
                "max_points": r.max_points,
                "comment": r.comment,
                "steps": next((t.get("steps_latex", []) for t in tasks
                               if t.get("num") == r.num), []),
            }
            for r in report.results
        ],
        "report_text": report.to_text(),
    }


# статика в конце, чтобы не перекрывать /api и /files
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
