"""Цепочка бесплатных VLM-бэкендов для распознавания рукописной математики.

Порядок: Gemini free tier -> OpenRouter free -> локальный Ollama.
Первый успешный ответ побеждает; rate-limit/ошибка -> следующий бэкенд.
Работа может состоять из нескольких страниц — все фото уходят одним запросом.
Ключи и модели задаются в .env (см. .env.example), всё — бесплатные тарифы.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re

import httpx

from .prompts import RECOGNITION_PROMPT, SYSTEM_PROMPT

log = logging.getLogger(__name__)

_TIMEOUT = httpx.Timeout(180.0, connect=15.0)

_OPERATIONS = {"integral", "derivative", "limit", "equation", "evaluate", "other"}


class RecognitionError(Exception):
    pass


def _extract_json(text: str) -> dict:
    """Достаёт JSON из ответа модели (терпимо к ```json-обёрткам и болтовне)."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise RecognitionError(f"В ответе модели нет JSON: {text[:200]!r}")
    payload = text[start:end + 1]
    # Модели пишут LaTeX с одиночным слэшем («\frac»), а json.loads превращает
    # \f в form feed, \t в таб и т.д. Дублируем слэш перед буквой, если он
    # ещё не экранирован: \frac -> \\frac (валидный JSON, исходный LaTeX).
    payload = re.sub(r"(?<!\\)\\(?=[a-zA-Z])", r"\\\\", payload)
    return json.loads(payload)


def _clean_latex(s) -> str:
    return str(s or "").strip().strip("$").strip()


def _valid_box(raw) -> list[int] | None:
    """[x1,y1,x2,y2] в 0-1000 или None, если модель вернула ерунду."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        x1, y1, x2, y2 = (int(float(v)) for v in raw)
    except (TypeError, ValueError):
        return None
    if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
        return None
    if (x2 - x1) * (y2 - y1) > 900 * 900:  # «вся страница» — не локализация
        return None
    return [x1, y1, x2, y2]


def _normalize_tasks(payload: dict) -> list[dict]:
    tasks = payload.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise RecognitionError("Модель вернула JSON без списка tasks")
    out = []
    for i, t in enumerate(tasks, 1):
        try:
            conf = float(t.get("confidence", 1.0))
        except (TypeError, ValueError):
            conf = 1.0
        op = str(t.get("operation", "other") or "other").strip().lower()
        try:
            page = max(1, int(t.get("page", 1)))
        except (TypeError, ValueError):
            page = 1
        out.append({
            "num": int(t.get("num", i)),
            "page": page,
            "problem_latex": _clean_latex(t.get("problem_latex")),
            "operation": op if op in _OPERATIONS else "other",
            "answer_latex": _clean_latex(t.get("answer_latex")),
            "model_answer_latex": _clean_latex(t.get("model_answer_latex")),
            "steps_latex": [_clean_latex(s) for s in t.get("steps_latex", []) if s],
            "illegible": bool(t.get("illegible", False)),
            "confidence": max(0.0, min(1.0, conf)),
            "error_box": _valid_box(t.get("error_box")),
            "comment": str(t.get("comment", "") or ""),
        })
    return out


# ------------------------------------------------------------------- бэкенды

def _gemini(images_b64: list[str], mime: str) -> list[dict]:
    key = os.environ["GEMINI_API_KEY"]
    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    parts = [{"text": RECOGNITION_PROMPT}]
    parts += [{"inline_data": {"mime_type": mime, "data": b64}}
              for b64 in images_b64]
    body = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"parts": parts}],
        "generationConfig": {"response_mime_type": "application/json",
                             "temperature": 0.1},
    }
    r = httpx.post(url, params={"key": key}, json=body, timeout=_TIMEOUT)
    r.raise_for_status()
    text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
    return _normalize_tasks(_extract_json(text))


def _openrouter(images_b64: list[str], mime: str) -> list[dict]:
    key = os.environ["OPENROUTER_API_KEY"]
    model = os.getenv("OPENROUTER_MODEL", "qwen/qwen2.5-vl-72b-instruct:free")
    content = [{"type": "text", "text": RECOGNITION_PROMPT}]
    content += [{"type": "image_url",
                 "image_url": {"url": f"data:{mime};base64,{b64}"}}
                for b64 in images_b64]
    r = httpx.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
        },
        timeout=_TIMEOUT,
    )
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"]
    return _normalize_tasks(_extract_json(text))


def _ollama(images_b64: list[str], mime: str) -> list[dict]:
    base = os.getenv("OLLAMA_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "qwen2.5vl:3b")
    r = httpx.post(
        f"{base}/api/chat",
        json={
            "model": model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": RECOGNITION_PROMPT,
                 "images": images_b64},
            ],
        },
        timeout=httpx.Timeout(900.0, connect=10.0),  # CPU-инференс медленный
    )
    r.raise_for_status()
    return _normalize_tasks(_extract_json(r.json()["message"]["content"]))


def available_backends() -> list[tuple[str, callable]]:
    """Бэкенды, для которых есть конфигурация, в порядке приоритета."""
    chain: list[tuple[str, callable]] = []
    if os.getenv("GEMINI_API_KEY"):
        chain.append(("Gemini (free tier)", _gemini))
    if os.getenv("OPENROUTER_API_KEY"):
        chain.append(("OpenRouter (free)", _openrouter))
    if os.getenv("OLLAMA_URL") or os.getenv("OLLAMA_MODEL"):
        chain.append(("Ollama (локально)", _ollama))
    return chain


def _merge_pages(pages: list[list[dict]]) -> list[dict]:
    """Слияние постраничных результатов.

    Слабые модели часто нумеруют каждую страницу заново с 1. Если номера
    очередной страницы конфликтуют с уже собранными — считаем, что нумерация
    начата заново, и сдвигаем её вслед за максимумом предыдущих страниц.
    """
    merged: dict[int, dict] = {}
    for tasks in pages:
        if not tasks:
            continue
        seen_max = max(merged) if merged else 0
        shift = seen_max if merged and min(t["num"] for t in tasks) <= seen_max else 0
        for t in tasks:
            num = t["num"] + shift
            cur = merged.get(num)
            if cur is None or t["confidence"] > cur["confidence"]:
                merged[num] = {**t, "num": num}
    return [merged[n] for n in sorted(merged)]


def recognize_work(images: bytes | list[bytes],
                   mime: str = "image/jpeg") -> tuple[list[dict], str]:
    """Фото работы (1+ страниц) -> (список заданий, имя сработавшего бэкенда)."""
    if isinstance(images, (bytes, bytearray)):
        images = [bytes(images)]
    if not images:
        raise RecognitionError("Не передано ни одного изображения")
    chain = available_backends()
    if not chain:
        raise RecognitionError(
            "Нет ни одного бэкенда распознавания. Заполните .env: "
            "GEMINI_API_KEY (бесплатно на aistudio.google.com/apikey), "
            "OPENROUTER_API_KEY или поднимите локальный Ollama.")

    images_b64 = [base64.b64encode(img).decode() for img in images]
    per_page_env = os.getenv("RECOGNIZE_PER_PAGE", "").strip()

    errors = []
    for name, fn in chain:
        try:
            # Маленькие локальные модели путаются в нескольких картинках —
            # для Ollama по умолчанию распознаём постранично и сливаем по
            # номерам заданий. Облачные VLM получают все страницы разом.
            # Переопределение: RECOGNIZE_PER_PAGE=1 (всем) или =0 (никому).
            per_page = (per_page_env == "1") or (per_page_env != "0" and fn is _ollama)
            if per_page and len(images_b64) > 1:
                page_results = []
                for page_i, b64 in enumerate(images_b64, 1):
                    page_tasks = fn([b64], mime)
                    for t in page_tasks:  # модель видела одну страницу
                        t["page"] = page_i
                    page_results.append(page_tasks)
                tasks = _merge_pages(page_results)
            else:
                tasks = fn(images_b64, mime)
            log.info("Распознано бэкендом: %s (%d стр., %d заданий)",
                     name, len(images_b64), len(tasks))
            return tasks, name
        except Exception as e:  # rate-limit, сеть, кривой JSON -> следующий
            log.warning("Бэкенд %s не сработал: %s", name, e)
            errors.append(f"{name}: {e}")
    raise RecognitionError("Все бэкенды не сработали:\n" + "\n".join(errors))
