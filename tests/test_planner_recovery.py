"""Restart and installer safeguards using persisted application state."""

import json
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

from robot_planner.maintenance import finish, prepare
from robot_planner.storage import Database


class RecoveryTests(unittest.TestCase):
    def test_restart_invalidates_sessions_and_never_resumes_motion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = Database(root)
            with db.db:
                db.db.execute("INSERT INTO jobs VALUES('test','running','{}',0,NULL)")
                db.db.execute(
                    "INSERT INTO sessions VALUES('token','user','csrf',9999999999)"
                )
            db.close()
            db = Database(root)
            try:
                job = db.db.execute("SELECT state,reason FROM jobs").fetchone()
                self.assertEqual(tuple(job), ("review", "SERVICE_RESTART"))
                self.assertEqual(
                    db.db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0], 0
                )
            finally:
                db.close()

    def test_update_refuses_active_job_then_backs_up_committed_wal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = Database(root)
            try:
                with db.db:
                    db.db.execute(
                        "INSERT INTO jobs VALUES('test','running','{}',0,NULL)"
                    )
                with self.assertRaises(RuntimeError):
                    prepare(root)
                with db.db:
                    db.db.execute("UPDATE jobs SET state='completed'")
                    db.set_setting("preserved", {"value": 42})
                prepare(root)
                backup = next((root / "backups").rglob("planner.sqlite3"))
                with closing(sqlite3.connect(backup)) as restored:
                    self.assertEqual(
                        json.loads(
                            restored.execute(
                                "SELECT value FROM settings WHERE key='preserved'"
                            ).fetchone()[0]
                        ),
                        {"value": 42},
                    )
                self.assertTrue(db.setting("maintenance"))
                finish(root)
                self.assertFalse(db.setting("maintenance"))
            finally:
                db.close()
