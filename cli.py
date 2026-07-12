"""CLI для демо без браузера.

Примеры:
  python cli.py generate --topic integral --difficulty 2 --variants 4
  python cli.py check out/student_work.jpg --key "1) 2x^2-6x+C" --key "2) 42"
  python cli.py check work.jpg --key-file data/answer_keys/1f3a9c2b.json --variant 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv


def cmd_generate(args):
    from core.generation import (TOPICS, build_variants, render_answers_pdf,
                                 render_paper_pdf)
    variants = build_variants(args.topic, args.difficulty, args.variants,
                              args.problems, seed=args.seed)
    out = Path(args.out)
    p1 = render_paper_pdf(variants, args.topic, args.difficulty, out / "variants.pdf")
    p2 = render_answers_pdf(variants, args.topic, args.difficulty, out / "answers.pdf")
    print(f"Тема: {TOPICS[args.topic][0]}, вариантов: {args.variants}")
    print(f"Задания: {p1}\nОтветы:   {p2}")


def cmd_check(args):
    from core.grading import grade_work
    from core.preprocessing import prepare_photo
    from core.recognition import recognize_work

    if args.key_file:
        stored = json.loads(Path(args.key_file).read_text(encoding="utf-8"))
        key = stored["variants"][str(args.variant)] if "variants" in stored else stored
    elif args.key:
        tasks = []
        for line in args.key:
            import re
            m = re.match(r"^(\d+)\s*[).:\-]\s*(.+)$", line.strip())
            if m:
                tasks.append({"num": int(m.group(1)), "answer": m.group(2), "points": 1})
            else:
                tasks.append({"num": len(tasks) + 1, "answer": line.strip(), "points": 1})
        key = {"tasks": tasks}
    else:
        sys.exit("Укажите ключ: --key '1) ответ' (можно несколько) или --key-file key.json")

    raw = Path(args.photo).read_bytes()
    prepared, quality = prepare_photo(raw)
    tasks, backend = recognize_work(prepared)
    print(f"Бэкенд распознавания: {backend}\n")
    print(grade_work(tasks, key, photo_quality=quality).to_text())


def main():
    load_dotenv()
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Ассистент преподавателя математики")
    sub = parser.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="сгенерировать контрольную (PDF)")
    g.add_argument("--topic", default="integral",
                   choices=["derivative", "integral", "limit", "quadratic"])
    g.add_argument("--difficulty", type=int, default=2, choices=[1, 2, 3])
    g.add_argument("--variants", type=int, default=4)
    g.add_argument("--problems", type=int, default=5)
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--out", default="out/cli")
    g.set_defaults(fn=cmd_generate)

    c = sub.add_parser("check", help="проверить фото работы")
    c.add_argument("photo", help="путь к фото/скану работы")
    c.add_argument("--key", action="append", help="строка ключа: '1) ответ'")
    c.add_argument("--key-file", help="JSON-ключ (в т.ч. из data/answer_keys/)")
    c.add_argument("--variant", type=int, default=1)
    c.set_defaults(fn=cmd_check)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
