"""Local CA certificate generation checks."""

from pathlib import Path
import tempfile
import unittest

from cryptography import x509
from cryptography.x509.oid import ExtensionOID

from robot_planner.tls import ensure_tls


class TlsCertificateTests(unittest.TestCase):
    def test_generated_chain_has_key_identifiers(self):
        with tempfile.TemporaryDirectory() as directory:
            server_path, _, ca_path = ensure_tls(Path(directory))
            ca = x509.load_pem_x509_certificate(ca_path.read_bytes())
            server = x509.load_pem_x509_certificate(server_path.read_bytes())

            ca.extensions.get_extension_for_oid(ExtensionOID.SUBJECT_KEY_IDENTIFIER)
            ca.extensions.get_extension_for_oid(ExtensionOID.AUTHORITY_KEY_IDENTIFIER)
            server.extensions.get_extension_for_oid(ExtensionOID.SUBJECT_KEY_IDENTIFIER)
            server.extensions.get_extension_for_oid(ExtensionOID.AUTHORITY_KEY_IDENTIFIER)


if __name__ == "__main__":
    unittest.main()
