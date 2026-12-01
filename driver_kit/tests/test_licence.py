# SPDX-License-Identifier: Apache-2.0
import base64
from datetime import datetime, timedelta, timezone
import json
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

from rp_driver_kit import DriverError, canonical_payload, verify_licence
from rp_driver_kit._workspace import TemporaryWorkspace

CRYPTOGRAPHY_INSTALLED = importlib.util.find_spec("cryptography") is not None
CRYPTOGRAPHY_IMPORT_ERROR = None
try:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
except ImportError as error:
    Ed25519PrivateKey = None
    CRYPTOGRAPHY_IMPORT_ERROR = str(error)


class MissingDependencyTests(unittest.TestCase):
    def test_missing_optional_dependency_fails_closed(self):
        with patch.dict("sys.modules", {"cryptography.hazmat.primitives.asymmetric.ed25519": None}):
            with self.assertRaises(DriverError) as error:
                verify_licence("missing", "driver:test", "1", {})
        self.assertEqual(error.exception.code, "LICENCE_INVALID")
        self.assertIn("cryptography package is missing", str(error.exception))

    def test_canonical_payload_exact_unicode(self):
        self.assertEqual(canonical_payload({"z": [], "customer": "Žilina", "a": None}),
                         '{"a":null,"customer":"Žilina","z":[]}'.encode("utf-8"))


@unittest.skipUnless(CRYPTOGRAPHY_INSTALLED, "Optional cryptography package is not installed")
class LicenceTests(unittest.TestCase):
    def setUp(self):
        if Ed25519PrivateKey is None:
            self.fail(f"Installed cryptography could not load: {CRYPTOGRAPHY_IMPORT_ERROR}")
        self.temp = TemporaryWorkspace(parent=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.private_key = Ed25519PrivateKey.generate()
        self.keys = {"test-key": self.private_key.public_key().public_bytes_raw()}
        self.payload = {"product": "driver:synthetic-camera", "serial": "FAKE-001", "customer": "Žilina",
                        "issued": "2026-01-01", "expires": None, "features": []}

    def document(self, payload=None):
        payload = payload or self.payload
        return {"licence": 1, "key_id": "test-key", "payload": payload,
                "signature": base64.b64encode(self.private_key.sign(canonical_payload(payload))).decode("ascii")}

    def write(self, document, name="camera.rpplicense"):
        (self.folder / name).write_text(json.dumps(document), encoding="utf-8")

    def verify(self):
        return verify_licence(self.folder, self.payload["product"], self.payload["serial"], self.keys)

    def test_valid_unicode_licence_and_public_key_object(self):
        self.write(self.document())
        self.assertEqual(self.verify(), self.payload)
        self.keys["test-key"] = self.private_key.public_key()
        self.assertEqual(self.verify(), self.payload)

    def test_no_matching_licence_requires_licence(self):
        for payload in (None, self.payload | {"product": "driver:other"}, self.payload | {"serial": "other"}):
            if payload is not None:
                self.write(self.document(payload))
            with self.assertRaises(DriverError) as error:
                self.verify()
            self.assertEqual(error.exception.code, "LICENCE_REQUIRED")

    def test_bad_signature_key_version_and_tampered_payload(self):
        original = self.document()
        for document in (original | {"signature": "!!!"}, original | {"key_id": "unknown"},
                         original | {"licence": 2}, original | {"payload": self.payload | {"customer": "Changed"}}):
            self.write(document)
            with self.assertRaises(DriverError) as error:
                self.verify()
            self.assertEqual(error.exception.code, "LICENCE_INVALID")
        self.write(original)
        self.keys["test-key"] = Ed25519PrivateKey.generate().public_key().public_bytes_raw()
        with self.assertRaises(DriverError) as error:
            self.verify()
        self.assertEqual(error.exception.code, "LICENCE_INVALID")

    def test_expiry_utc_today_is_valid_yesterday_is_invalid(self):
        today = datetime.now(timezone.utc).date()
        self.write(self.document(self.payload | {"expires": today.isoformat()}))
        self.assertEqual(self.verify()["expires"], today.isoformat())
        self.write(self.document(self.payload | {"expires": (today - timedelta(days=1)).isoformat()}))
        with self.assertRaises(DriverError) as error:
            self.verify()
        self.assertEqual(error.exception.code, "LICENCE_INVALID")

    def test_valid_matching_file_wins_among_invalid_and_unrelated_files(self):
        (self.folder / "broken.rpplicense").write_text("{")
        self.write(self.document() | {"signature": "invalid"}, "invalid.rpplicense")
        self.write(self.document(self.payload | {"serial": "other"}), "other.rpplicense")
        self.write(self.document(), "valid.rpplicense")
        self.assertEqual(self.verify(), self.payload)
