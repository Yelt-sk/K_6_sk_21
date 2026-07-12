"""Замер точности распознавания на размеченном наборе фото.

Формат набора:
  eval/dataset/*.jpg|png            — фото работ
  eval/dataset/labels.json          — разметка:
    {"work1.jpg": {"tasks": [{"num": 1, "answer": "2x^2-6x+C"}, ...]}, ...}

Метрика — доля заданий, где распознанный финальный ответ математически
эквивалентен размеченному (цель по ТЗ: >= 85%).

Запуск:  python -m eval.run_eval [--dataset eval/dataset]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from core.grading import compare_answers
from core.preprocessing import prepare_photo
from core.recognition import recognize_work


def main():
    load_dotenv()
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eval/dataset")
    args = ap.parse_args()

    dataset = Path(args.dataset)
    labels_path = dataset / "labels.json"
    if not labels_path.exists():
        sys.exit(f"Нет разметки {labels_path}. Сложите фото и labels.json в {dataset}/")
    labels = json.loads(labels_path.read_text(encoding="utf-8"))

    total = correct = illegible = 0
    t0 = time.time()
    for fname, gt in labels.items():
        img = dataset / fname
        if not img.exists():
            print(f"⚠️ пропуск: нет файла {img}")
            continue
        try:
            prepared, _quality = prepare_photo(img.read_bytes())
            tasks, backend = recognize_work(prepared)
        except Exception as e:
            print(f"❌ {fname}: распознавание упало: {e}")
            total += len(gt["tasks"])
            continue
        by_num = {t["num"]: t for t in tasks}
        for gt_task in gt["tasks"]:
            total += 1
            rec = by_num.get(gt_task["num"])
            if rec is None:
                print(f"  {fname} №{gt_task['num']}: не найдено")
                continue
            if rec.get("illegible"):
                illegible += 1
            if compare_answers(rec.get("answer_latex", ""), gt_task["answer"]):
                correct += 1
            else:
                print(f"  {fname} №{gt_task['num']}: "
                      f"{rec.get('answer_latex')!r} != {gt_task['answer']!r}")

    dt = time.time() - t0
    print("\n===== ИТОГ =====")
    print(f"Заданий:              {total}")
    print(f"Распознано верно:     {correct} ({100 * correct / max(total, 1):.1f}%)")
    print(f"Помечено неразборчиво:{illegible}")
    print(f"Время:                {dt:.0f} c ({dt / max(total, 1):.1f} c/задание)")
    print("Цель по ТЗ: >= 85% на читаемых работах")


if __name__ == "__main__":
    main()
