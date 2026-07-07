"""Цепочка бесплатных VLM-бэкендов для распознавания рукописной математики.

Порядок: Gemini free tier -> OpenRouter free -> локальный Ollama.
Первый успешный ответ побеждает; rate-limit/ошибка -> следующий бэкенд.
Ключи и модели задаются в .env (см. .env.example), всё — бесплатные тарифы.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re

import httpx

from .prompts import RECOGNITION_PROMPT

log = logging.getLogger(__name__)

_TIMEOUT = httpx.Timeout(120.0, connect=15.0)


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


def _normalize_tasks(payload: dict) -> list[dict]:
    tasks = payload.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise RecognitionError("Модель вернула JSON без списка tasks")
    out = []
    for i, t in enumerate(tasks, 1):
        out.append({
            "num": int(t.get("num", i)),
            "answer_latex": str(t.get("answer_latex", "") or "").strip().strip("$").strip(),
            "steps_latex": [str(s).strip().strip("$").strip()
                            for s in t.get("steps_latex", []) if s],
            "illegible": bool(t.get("illegible", False)),
            "comment": str(t.get("comment", "") or ""),
        })
    return out


# ------------------------------------------------------------------- бэкенды

def _gemini(image_b64: str, mime: str) -> list[dict]:
    key = os.environ["GEMINI_API_KEY"]
    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "contents": [{"parts": [
            {"text": RECOGNITION_PROMPT},
            {"inline_data": {"mime_type": mime, "data": image_b64}},
        ]}],
        "generationConfig": {"response_mime_type": "application/json",
                             "temperature": 0.1},
    }
    r = httpx.post(url, params={"key": key}, json=body, timeout=_TIMEOUT)
    r.raise_for_status()
    text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
    return _normalize_tasks(_extract_json(text))


def _openrouter(image_b64: str, mime: str) -> list[dict]:
    key = os.environ["OPENROUTER_API_KEY"]
    model = os.getenv("OPENROUTER_MODEL", "qwen/qwen2.5-vl-72b-instruct:free")
    r = httpx.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": model,
            "temperature": 0.1,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": RECOGNITION_PROMPT},
                {"type": "image_url",
                 "image_url": {"url": f"data:{mime};base64,{image_b64}"}},
            ]}],
        },
        timeout=_TIMEOUT,
    )
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"]
    return _normalize_tasks(_extract_json(text))


def _ollama(image_b64: str, mime: str) -> list[dict]:
    base = os.getenv("OLLAMA_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "qwen2.5vl:7b")
    r = httpx.post(
        f"{base}/api/chat",
        json={
            "model": model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
            "messages": [{"role": "user", "content": RECOGNITION_PROMPT,
                          "images": [image_b64]}],
        },
        timeout=httpx.Timeout(600.0, connect=10.0),  # CPU-инференс медленный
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


def recognize_work(image_bytes: bytes, mime: str = "image/jpeg") -> tuple[list[dict], str]:
    """Фото работы -> (список заданий, имя сработавшего бэкенда)."""
    chain = available_backends()
    if not chain:
        raise RecognitionError(
            "Нет ни одного бэкенда распознавания. Заполните .env: "
            "GEMINI_API_KEY (бесплатно на aistudio.google.com/apikey), "
            "OPENROUTER_API_KEY или поднимите локальный Ollama.")
    image_b64 = base64.b64encode(image_bytes).decode()
    errors = []
    for name, fn in chain:
        try:
            tasks = fn(image_b64, mime)
            log.info("Распознано бэкендом: %s (%d заданий)", name, len(tasks))
            return tasks, name
        except Exception as e:  # rate-limit, сеть, кривой JSON -> следующий
            log.warning("Бэкенд %s не сработал: %s", name, e)
            errors.append(f"{name}: {e}")
    raise RecognitionError("Все бэкенды не сработали:\n" + "\n".join(errors))
