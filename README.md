# 🎓 Ассистент преподавателя математики

Кейс №6 (РУДН × Школа 21): веб-приложение, которое **проверяет рукописные
работы по фото** и **генерирует варианты контрольных с ответами**.
Всё работает на бесплатных сервисах; веса моделей хранятся на `D:`.

## Быстрый старт

```powershell
pip install -r requirements.txt
copy .env.example .env    # заполнить хотя бы один бэкенд распознавания
uvicorn api.main:app --port 8000
# открыть http://localhost:8000
```

Без браузера:

```powershell
python cli.py generate --topic integral --difficulty 2 --variants 4
python cli.py check work.jpg --key "1) 2x^2-6x+C" --key "2) 42"
```

## Как это устроено

**Проверка работы** — фото → OpenCV (тени/блики/наклон) → VLM возвращает
строгий JSON (номер задания, шаги, финальный ответ в LaTeX, флаг
«неразборчиво») → [Math-Verify](https://github.com/huggingface/Math-Verify) +
SymPy сверяют ответ с ключом **символьно** (`1/2` ≡ `0.5` ≡ `\frac{2}{4}`) →
отчёт с вердиктами ✅/❌/⚠️ и баллами. Вердикт даёт математика, а не LLM —
результат воспроизводим.

**Генерация контрольной** — параметризованные шаблоны (производные,
интегралы, пределы, квадратные уравнения) → SymPy вычисляет эталонные ответы
(корректность гарантирована по построению) → два PDF: варианты и лист ответов
(рендер matplotlib, TeX ставить не нужно). Ключ ответов сохраняется и сразу
пригоден для проверки работ по этой КР (поле «ID контрольной»).

## Бэкенды распознавания (все бесплатные, перебираются по цепочке)

| Бэкенд | Как включить |
|---|---|
| Gemini free tier | ключ с <https://aistudio.google.com/apikey> → `GEMINI_API_KEY` |
| OpenRouter free | ключ с <https://openrouter.ai/keys> → `OPENROUTER_API_KEY` |
| Ollama Cloud | `ollama signin`, затем `OLLAMA_MODEL=qwen3.5:cloud` |
| Ollama локально (офлайн/конфиденциально) | `ollama pull qwen2.5vl:3b`, `OLLAMA_MODEL=qwen2.5vl:3b` |

Веса локальных моделей кладутся на `D:` — переменная окружения
`OLLAMA_MODELS` (на этой машине уже указывает на `D:\dev\ollama\models`).
При rate-limit или ошибке система автоматически переходит к следующему
бэкенду цепочки.

## Замер точности (метрика ТЗ: ≥85%)

Сложите фото в `eval/dataset/` + разметку `labels.json`
(формат в шапке [eval/run_eval.py](eval/run_eval.py)) и запустите:

```powershell
python -m eval.run_eval
```

## Структура

```
api/        FastAPI: /api/check, /api/generate, статика UI
web/        одностраничный интерфейс (без сборки, MathJax с CDN)
core/
  recognition/    цепочка VLM-бэкендов + промпт со строгим JSON
  grading/        Math-Verify/SymPy: символьная сверка с ключом
  generation/     шаблоны задач + SymPy + PDF (без TeX)
  preprocessing/  OpenCV: выравнивание освещения, deskew, resize
eval/       замер точности распознавания на размеченном наборе
cli.py      демо из консоли
```

## На чём основано (open source)

- [Math-Verify](https://github.com/huggingface/Math-Verify),
  [latex2sympy2_extended](https://github.com/huggingface/latex2sympy2_extended) — сверка ответов
- подход к генерации — [examgen](https://github.com/thearn/examgen)
- методика VLM-оценки рукописных решений — [VEHME](https://vehme.github.io/)
- офлайн-распознавание формул (опция) — [Pix2Text](https://github.com/breezedeus/Pix2Text)
