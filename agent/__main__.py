"""Запуск: python -m agent --input <документ> --output <отчёт.md>"""

from __future__ import annotations

import argparse
import sys

from .errors import AgentError


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # кириллица в консоли Windows
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        prog="python -m agent",
        description="Статическая проверка качества документа с требованиями "
                    "(ISO/IEC/IEEE 29148:2018, IEEE 830-1998).",
    )
    parser.add_argument("--input", "-i", required=True, help="путь к документу требований (.pdf, .md, .txt, .docx)")
    parser.add_argument("--output", "-o", required=True, help="путь к файлу отчёта (.md)")
    args = parser.parse_args(argv)

    from .pipeline import run

    try:
        run(args.input, args.output)
    except AgentError as e:
        print(f"\nОшибка: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nПрервано пользователем.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
