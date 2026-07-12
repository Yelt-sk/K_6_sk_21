"""Хранилище: пакеты проверки (jobs), работы (works), фото. SQLite, stdlib.

Работа (work) — единица проверки: 1+ фото, отчёт, статус. Пакет (job) —
группа работ, проверяемых одним заходом (одиночная проверка = пакет из
одной работы). Фото хранятся файлами в data/photos/{work_id}/ и нужны
для ручной перепроверки; хранение можно отключить в настройках UI.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_DB_PATH = _ROOT / "data" / "app.db"
PHOTOS_DIR = _ROOT / "data" / "photos"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    created TEXT NOT NULL,
    grp TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'queued',      -- queued|processing|done
    total INTEGER NOT NULL DEFAULT 0,
    done INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS works (
    id TEXT PRIMARY KEY,
    job_id TEXT,
    created TEXT NOT NULL,
    grp TEXT NOT NULL DEFAULT '',
    student TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT 'key',           -- key | auto (без ключа)
    status TEXT NOT NULL DEFAULT 'queued',      -- queued|processing|done|error
    backend TEXT NOT NULL DEFAULT '',
    score INTEGER NOT NULL DEFAULT 0,
    max_score INTEGER NOT NULL DEFAULT 0,
    confidence INTEGER NOT NULL DEFAULT 0,
    needs_review INTEGER NOT NULL DEFAULT 0,
    reviewed INTEGER NOT NULL DEFAULT 0,        -- препод вносил правки
    report TEXT NOT NULL DEFAULT '{}',
    photos TEXT NOT NULL DEFAULT '[]',          -- JSON: имена файлов страниц
    error TEXT NOT NULL DEFAULT ''
);
"""

_WORK_SUMMARY_COLS = ("id, job_id, created, grp, student, mode, status, backend,"
                      " score, max_score, confidence, needs_review, reviewed, error")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _migrate_v1(conn: sqlite3.Connection) -> None:
    """Переносит записи старой таблицы checks в works."""
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='checks'"
    ).fetchone()
    if row is None:
        return
    for c in conn.execute("SELECT * FROM checks").fetchall():
        conn.execute(
            "INSERT OR IGNORE INTO works (id, job_id, created, grp, student,"
            " mode, status, backend, score, max_score, confidence,"
            " needs_review, reviewed, report, photos)"
            " VALUES (?,NULL,?,?,?,'key','done',?,?,?,?,?,0,?,'[]')",
            (c["id"], c["created"], c["grp"], c["student"], c["backend"],
             c["score"], c["max_score"], c["confidence"], c["needs_review"],
             c["report"]))
    conn.execute("DROP TABLE checks")


def _conn() -> sqlite3.Connection:
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(_DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    _migrate_v1(conn)
    return conn


# ---------------------------------------------------------------------- jobs

def create_job(grp: str, total: int) -> str:
    job_id = uuid.uuid4().hex[:12]
    with _conn() as conn:
        conn.execute("INSERT INTO jobs VALUES (?,?,?,?,?,0)",
                     (job_id, _now(), grp.strip()[:60], "queued", total))
    return job_id


def bump_job(job_id: str) -> None:
    """Отмечает ещё одну завершённую работу пакета."""
    with _conn() as conn:
        conn.execute("UPDATE jobs SET done = done + 1,"
                     " status = CASE WHEN done + 1 >= total THEN 'done'"
                     " ELSE 'processing' END WHERE id = ?", (job_id,))


def get_job(job_id: str) -> dict | None:
    with _conn() as conn:
        job = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if job is None:
            return None
        works = conn.execute(
            f"SELECT {_WORK_SUMMARY_COLS} FROM works WHERE job_id = ?"
            " ORDER BY created", (job_id,)).fetchall()
    d = dict(job)
    d["works"] = [dict(w) for w in works]
    return d


# --------------------------------------------------------------------- works

def create_work(*, job_id: str | None, grp: str, student: str, mode: str,
                photos: list[str]) -> str:
    work_id = uuid.uuid4().hex[:12]
    with _conn() as conn:
        conn.execute(
            "INSERT INTO works (id, job_id, created, grp, student, mode,"
            " status, photos) VALUES (?,?,?,?,?,?,'queued',?)",
            (work_id, job_id, _now(), grp.strip()[:60], student.strip()[:80],
             mode, json.dumps(photos)))
    return work_id


def set_work_status(work_id: str, status: str, error: str = "") -> None:
    with _conn() as conn:
        conn.execute("UPDATE works SET status = ?, error = ? WHERE id = ?",
                     (status, error[:500], work_id))


def finish_work(work_id: str, *, backend: str, score: int, max_score: int,
                confidence: int, needs_review: bool, report: dict) -> None:
    with _conn() as conn:
        conn.execute(
            "UPDATE works SET status='done', backend=?, score=?, max_score=?,"
            " confidence=?, needs_review=?, report=? WHERE id=?",
            (backend, score, max_score, confidence, int(needs_review),
             json.dumps(report, ensure_ascii=False), work_id))


def update_work_report(work_id: str, *, report: dict, score: int,
                       confidence: int, needs_review: bool) -> None:
    """После правок преподавателя (reviewed=1)."""
    with _conn() as conn:
        conn.execute(
            "UPDATE works SET report=?, score=?, confidence=?, needs_review=?,"
            " reviewed=1 WHERE id=?",
            (json.dumps(report, ensure_ascii=False), score, confidence,
             int(needs_review), work_id))


def get_work(work_id: str) -> dict | None:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM works WHERE id = ?",
                           (work_id,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    d["report"] = json.loads(d["report"] or "{}")
    d["photos"] = json.loads(d["photos"] or "[]")
    return d


def list_works(grp: str | None = None, limit: int = 300) -> list[dict]:
    q = f"SELECT {_WORK_SUMMARY_COLS} FROM works"
    args: tuple = ()
    if grp:
        q += " WHERE grp = ?"
        args = (grp,)
    q += " ORDER BY created DESC LIMIT ?"
    with _conn() as conn:
        rows = conn.execute(q, args + (limit,)).fetchall()
    return [dict(r) for r in rows]


def delete_work(work_id: str) -> bool:
    with _conn() as conn:
        cur = conn.execute("DELETE FROM works WHERE id = ?", (work_id,))
    shutil.rmtree(PHOTOS_DIR / work_id, ignore_errors=True)
    return cur.rowcount > 0


def list_groups() -> list[dict]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT grp, COUNT(*) AS total, SUM(needs_review) AS flagged"
            " FROM works GROUP BY grp ORDER BY MAX(created) DESC").fetchall()
    return [{"group": r["grp"], "total": r["total"],
             "flagged": r["flagged"] or 0} for r in rows]


# --------------------------------------------------------------------- photos

def save_photo(work_id: str, index: int, data: bytes) -> str:
    d = PHOTOS_DIR / work_id
    d.mkdir(parents=True, exist_ok=True)
    name = f"{index}.jpg"
    (d / name).write_bytes(data)
    return name


def photo_path(work_id: str, name: str) -> Path | None:
    if "/" in name or "\\" in name or ".." in name:
        return None
    p = PHOTOS_DIR / work_id / name
    return p if p.exists() else None
