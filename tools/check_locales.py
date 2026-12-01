"""Check that every interface language file matches the English reference.

The interface texts live in ``frontend/src/locales/<code>.json``. ``en.json`` is
the reference; every other file must have the same keys and the same
``{{placeholders}}`` in each value. Values are translations, so they are not
compared.

Usage (from the repository root)::

    python tools/check_locales.py

Exits with 0 when every file matches and with 1 when a key is missing, a key is
extra, a placeholder differs, or a file cannot be read.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List

REFERENCE_CODE = "en"
PLACEHOLDER = re.compile(r"\{\{\s*([^{}]+?)\s*\}\}")


def default_locales_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "frontend" / "src" / "locales"


def placeholders(value: str) -> List[str]:
    return PLACEHOLDER.findall(value)


def load_locale(path: Path) -> Dict[str, str]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("the file does not hold a JSON object")
    for key, value in data.items():
        if not isinstance(value, str):
            raise ValueError(f'value of "{key}" is not a string')
    return data


def compare_locale(
    code: str, messages: Dict[str, str], reference: Dict[str, str]
) -> List[str]:
    problems: List[str] = []
    for key in reference:
        if key not in messages:
            problems.append(f"missing key: {key}")
    for key in messages:
        if key not in reference:
            problems.append(f"extra key: {key}")
    for key, expected in reference.items():
        if key not in messages:
            continue
        expected_placeholders = set(placeholders(expected))
        actual_placeholders = set(placeholders(messages[key]))
        if expected_placeholders != actual_placeholders:
            missing = sorted(expected_placeholders - actual_placeholders)
            unexpected = sorted(actual_placeholders - expected_placeholders)
            details = []
            if missing:
                details.append("missing " + ", ".join("{{" + name + "}}" for name in missing))
            if unexpected:
                details.append("unexpected " + ", ".join("{{" + name + "}}" for name in unexpected))
            problems.append(f"placeholder mismatch: {key} ({'; '.join(details)})")
    return problems


def run(locales_dir: Path) -> int:
    reference_path = locales_dir / f"{REFERENCE_CODE}.json"
    if not reference_path.is_file():
        print(f"error: the reference file {reference_path} does not exist")
        return 1
    try:
        reference = load_locale(reference_path)
    except (OSError, ValueError) as error:
        print(f"error: {reference_path.name} cannot be read: {error}")
        return 1
    print(f"{reference_path.name}: {len(reference)} keys (reference)")

    failed = False
    for path in sorted(locales_dir.glob("*.json")):
        if path == reference_path:
            continue
        code = path.stem
        try:
            messages = load_locale(path)
        except (OSError, ValueError) as error:
            print(f"error: {path.name} cannot be read: {error}")
            failed = True
            continue
        problems = compare_locale(code, messages, reference)
        print(f"{path.name}: {len(messages)} keys")
        for problem in problems:
            print(f"  {problem}")
        if problems:
            failed = True
        else:
            print("  OK")

    if failed:
        print("locale check failed")
        return 1
    print("locale check passed")
    return 0


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--locales-dir",
        type=Path,
        default=default_locales_dir(),
        help="directory with the language JSON files (default: frontend/src/locales)",
    )
    arguments = parser.parse_args(argv)
    return run(arguments.locales_dir)


if __name__ == "__main__":
    sys.exit(main())
