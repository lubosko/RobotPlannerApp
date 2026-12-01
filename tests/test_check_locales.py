"""Tests for tools/check_locales.py, the interface language file check."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPOSITORY_ROOT / "tools" / "check_locales.py"
_SCRATCH_COUNTER = 0


def run_check(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *arguments],
        cwd=str(REPOSITORY_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


class CheckLocalesTest(unittest.TestCase):
    def setUp(self) -> None:
        # tempfile.mkdtemp inherits a denied ACL on this PC, so the scratch
        # folder goes under the repository's tmp/ like the other tests do.
        global _SCRATCH_COUNTER
        _SCRATCH_COUNTER += 1
        self.scratch = (
            REPOSITORY_ROOT / "tmp" / f"check_locales_{os.getpid()}_{_SCRATCH_COUNTER}"
        )
        self.locales = self.scratch / "locales"
        self.locales.mkdir(parents=True, exist_ok=False)

    def tearDown(self) -> None:
        shutil.rmtree(self.scratch, ignore_errors=True)

    def write_locale(self, code: str, messages: dict) -> None:
        (self.locales / f"{code}.json").write_text(
            json.dumps(messages, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def test_repository_locales_pass(self) -> None:
        result = run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("locale check passed", result.stdout)
        self.assertIn("en.json:", result.stdout)
        self.assertIn("sk.json:", result.stdout)

    def test_missing_extra_and_placeholder_are_reported(self) -> None:
        self.write_locale(
            "en",
            {
                "languageName": "English",
                "greeting": "Hello {{name}}",
                "onlyEnglish": "Only here",
            },
        )
        self.write_locale(
            "sk",
            {
                "languageName": "Slovenčina",
                "greeting": "Ahoj {{meno}}",
                "onlySlovak": "Len tu",
            },
        )
        result = run_check("--locales-dir", str(self.locales))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("missing key: onlyEnglish", result.stdout)
        self.assertIn("extra key: onlySlovak", result.stdout)
        self.assertIn("placeholder mismatch: greeting", result.stdout)
        self.assertIn("{{name}}", result.stdout)
        self.assertIn("{{meno}}", result.stdout)
        self.assertIn("locale check failed", result.stdout)

    def test_new_language_with_the_same_keys_passes(self) -> None:
        messages = {"languageName": "English", "greeting": "Hello {{name}}"}
        self.write_locale("en", messages)
        self.write_locale("sk", {"languageName": "Slovenčina", "greeting": "Ahoj {{name}}"})
        self.write_locale("de", {"languageName": "Deutsch", "greeting": "Hallo {{name}}"})
        result = run_check("--locales-dir", str(self.locales))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("de.json: 2 keys", result.stdout)
        self.assertIn("locale check passed", result.stdout)

    def test_unreadable_language_file_fails(self) -> None:
        self.write_locale("en", {"languageName": "English", "greeting": "Hello"})
        (self.locales / "sk.json").write_text("{not json", encoding="utf-8")
        result = run_check("--locales-dir", str(self.locales))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("sk.json cannot be read", result.stdout)

    def test_missing_reference_file_fails(self) -> None:
        self.write_locale("sk", {"languageName": "Slovenčina"})
        result = run_check("--locales-dir", str(self.locales))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("reference file", result.stdout)
        self.assertIn("does not exist", result.stdout)


if __name__ == "__main__":
    unittest.main()
