"""Installer preflight and consistent SQLite backups without starting the service."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import time

ACTIVE_STATES = ("running", "paused", "pause_requested", "stopping", "review")


def ensure_idle(connection):
    placeholders = ",".join("?" for _ in ACTIVE_STATES)
    if connection.execute(
        f"SELECT 1 FROM jobs WHERE state IN ({placeholders})", ACTIVE_STATES
    ).fetchone():
        raise RuntimeError("Finish or reconcile the active task before updating")


def prepare(directory: Path):
    database = directory / "planner.sqlite3"
    if not database.exists():
        return
    connection = sqlite3.connect(database, timeout=10)
    try:
        connection.execute("BEGIN IMMEDIATE")
        ensure_idle(connection)
        connection.execute(
            "INSERT OR REPLACE INTO settings VALUES('maintenance','true')"
        )
        connection.commit()
        backup_dir = directory / "backups" / str(time.time_ns())
        backup_dir.mkdir(parents=True)
        # SQLite backup includes committed WAL contents and does not copy a torn database.
        with closing(sqlite3.connect(backup_dir / "planner.sqlite3")) as target:
            connection.backup(target)
    finally:
        connection.close()


def finish(directory: Path):
    database = directory / "planner.sqlite3"
    if not database.exists():
        return
    connection = sqlite3.connect(database, timeout=10)
    try:
        connection.execute("BEGIN IMMEDIATE")
        ensure_idle(connection)
        connection.execute(
            "INSERT OR REPLACE INTO settings VALUES('maintenance','false')"
        )
        connection.commit()
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--finish", action="store_true")
    args = parser.parse_args()
    try:
        (finish if args.finish else prepare)(args.data)
    except Exception as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    main()
