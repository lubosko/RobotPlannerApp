"""Tray startup and HTTPS trust regression checks."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class TrayPackagingTests(unittest.TestCase):
    def test_silent_install_starts_tray_for_original_user(self):
        installer = (ROOT / "packaging" / "RobotPlanner.iss").read_text(
            encoding="utf-8"
        )
        tray_run = next(
            line for line in installer.splitlines()
            if "robot_planner.tray" in line and line.startswith("Filename:")
        )
        self.assertIn("runasoriginaluser", tray_run)
        self.assertNotIn("postinstall", tray_run)
        self.assertNotIn("skipifsilent", tray_run)
        self.assertIn("runasoriginaluser", tray_run)

    def test_tray_uses_installed_ca_for_health_checks(self):
        source = (ROOT / "robot_planner" / "tray.py").read_text(encoding="utf-8")
        self.assertIn('"robot-planner-ca.crt"', source)
        self.assertEqual(source.count("context=tls_context()"), 2)
        self.assertNotIn("_create_unverified_context", source)
        self.assertIn("VERIFY_X509_STRICT", source)


if __name__ == "__main__":
    unittest.main()
