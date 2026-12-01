"""Versioned local application database and password utilities."""

import hashlib
import hmac
import json
from pathlib import Path
import secrets
import sqlite3
import threading
import time


def password_hash(password: str) -> str:
    if len(password) < 10 or len(password) > 256:
        raise ValueError("PASSWORD_LENGTH")
    salt = secrets.token_hex(16)
    digest = hashlib.scrypt(
        password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1
    ).hex()
    return f"scrypt:{salt}:{digest}"


def password_matches(password: str, stored: str) -> bool:
    if len(password) > 256:
        return False
    _, salt, expected = stored.split(":")
    actual = hashlib.scrypt(
        password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1
    ).hex()
    return hmac.compare_digest(actual, expected)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Database:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.lock = threading.RLock()
        self.db = sqlite3.connect(
            directory / "planner.sqlite3", check_same_thread=False
        )
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version > 3:
            raise RuntimeError("DATABASE_VERSION_TOO_NEW")
        if version == 0:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY, username TEXT UNIQUE,
                    password TEXT, role TEXT, enabled INTEGER DEFAULT 1);
                CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, user_id TEXT,
                    csrf TEXT, expires REAL);
                CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
                CREATE TABLE IF NOT EXISTS profiles(kind TEXT, id TEXT, revision INTEGER,
                    payload TEXT, PRIMARY KEY(kind,id,revision));
                CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, state TEXT, snapshot TEXT,
                    created REAL, reason TEXT);
                CREATE TABLE IF NOT EXISTS receipts(id TEXT PRIMARY KEY, actor TEXT,
                    fingerprint TEXT, result TEXT);
                CREATE TABLE IF NOT EXISTS events(sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ns INTEGER, type TEXT, actor TEXT, payload TEXT);
                PRAGMA user_version=1;
            """)
            version = 1
        if version == 1:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS robot_models(
                    model_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    status TEXT NOT NULL,
                    package_hash TEXT NOT NULL,
                    manifest TEXT NOT NULL,
                    report TEXT NOT NULL,
                    created REAL NOT NULL,
                    PRIMARY KEY(model_id,version)
                );
                PRAGMA user_version=2;
            """)
            version = 2
        if version == 2:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS profile_visibility(
                    kind TEXT NOT NULL,
                    id TEXT NOT NULL,
                    archived INTEGER NOT NULL DEFAULT 0,
                    updated_ns INTEGER NOT NULL,
                    actor TEXT NOT NULL,
                    PRIMARY KEY(kind,id)
                );
                PRAGMA user_version=3;
            """)
        # Personal access tokens for language-model clients (MCP assistant,
        # 2026-10-30).  Added without raising user_version: the installed
        # service refuses a newer version, and it shares this data directory
        # with a server run from source; an extra table does not disturb it.
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS api_tokens(
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                token_hash TEXT NOT NULL UNIQUE,
                created_ns INTEGER NOT NULL,
                last_used_ns INTEGER,
                revoked INTEGER NOT NULL DEFAULT 0
            )"""
        )
        with self.db:
            self.db.execute("DELETE FROM sessions")
            self.db.execute(
                "UPDATE jobs SET state='review', reason='SERVICE_RESTART' WHERE state IN ('running','paused','pause_requested','stopping')"
            )

    def setting(self, key, default=None):
        row = self.db.execute(
            "SELECT value FROM settings WHERE key=?", (key,)
        ).fetchone()
        return json.loads(row[0]) if row else default

    def set_setting(self, key, value):
        self.db.execute(
            "INSERT OR REPLACE INTO settings VALUES(?,?)", (key, json.dumps(value))
        )

    def event(self, kind, payload, actor="system"):
        self.db.execute(
            "INSERT INTO events VALUES(NULL,?,?,?,?)",
            (time.time_ns(), kind, actor, json.dumps(payload)),
        )

    def events(self, after=0, limit=500):
        return [
            dict(row, payload=json.loads(row["payload"]))
            for row in self.db.execute(
                "SELECT * FROM events WHERE sequence>? ORDER BY sequence LIMIT ?",
                (after, limit),
            )
        ]

    def profiles(self, kind, include_archived=False):
        # In the order the profiles were first saved, oldest first. The
        # interface takes the last verified calibration as the current one;
        # ordered by id it took a random one (seen 2026-10-15: the cell kept
        # the calibration of 13 October although newer ones existed).
        values = [
            dict(
                json.loads(row[0]),
                archived=bool(row[1]),
            )
            for row in self.db.execute(
                """
            SELECT p.payload,COALESCE(v.archived,0) FROM profiles p JOIN
            (SELECT id,MAX(revision) revision,MIN(rowid) created FROM profiles WHERE kind=? GROUP BY id) latest
            ON p.id=latest.id AND p.revision=latest.revision
            LEFT JOIN profile_visibility v ON v.kind=p.kind AND v.id=p.id
            WHERE p.kind=? ORDER BY latest.created
        """,
                (kind, kind),
            )
        ]
        return values if include_archived else [value for value in values if not value["archived"]]

    def set_profile_archived(self, kind, id, archived, actor):
        self.profile(kind, id)
        self.db.execute(
            """
            INSERT INTO profile_visibility(kind,id,archived,updated_ns,actor)
            VALUES(?,?,?,?,?)
            ON CONFLICT(kind,id) DO UPDATE SET
                archived=excluded.archived,
                updated_ns=excluded.updated_ns,
                actor=excluded.actor
            """,
            (kind, id, int(bool(archived)), time.time_ns(), actor),
        )

    def profile_archived(self, kind, id):
        row = self.db.execute(
            "SELECT archived FROM profile_visibility WHERE kind=? AND id=?",
            (kind, id),
        ).fetchone()
        return bool(row and row[0])

    def delete_archived_profile(self, kind, id):
        """Delete every revision of an archived profile; return how many."""
        if not self.profile_archived(kind, id):
            raise ValueError("PROFILE_NOT_ARCHIVED")
        count = self.db.execute(
            "DELETE FROM profiles WHERE kind=? AND id=?", (kind, id)
        ).rowcount
        self.db.execute(
            "DELETE FROM profile_visibility WHERE kind=? AND id=?", (kind, id)
        )
        return count

    def delete_archived_object(self, id):
        """Delete an archived object and its manipulation profiles.

        Job snapshots and audit events are intentionally retained because they
        are self-contained historical evidence rather than live references.
        """
        object_rows = self.db.execute(
            "SELECT payload FROM profiles WHERE kind='objects' AND id=?",
            (id,),
        ).fetchall()
        if not object_rows:
            raise ValueError("PROFILE_NOT_FOUND")
        if not self.profile_archived("objects", id):
            raise ValueError("PROFILE_NOT_ARCHIVED")
        manipulation_ids = {
            payload["id"]
            for row in self.db.execute(
                "SELECT payload FROM profiles WHERE kind='manipulations'"
            )
            if (payload := json.loads(row[0])).get("object_id") == id
        }
        for manipulation_id in manipulation_ids:
            self.db.execute(
                "DELETE FROM profiles WHERE kind='manipulations' AND id=?",
                (manipulation_id,),
            )
            self.db.execute(
                "DELETE FROM profile_visibility WHERE kind='manipulations' AND id=?",
                (manipulation_id,),
            )
        self.db.execute(
            "DELETE FROM profiles WHERE kind='objects' AND id=?", (id,)
        )
        self.db.execute(
            "DELETE FROM profile_visibility WHERE kind='objects' AND id=?", (id,)
        )
        return {
            "object_revisions_deleted": len(object_rows),
            "manipulations_deleted": len(manipulation_ids),
        }

    def profile(self, kind, id, revision=None):
        if revision is None:
            row = self.db.execute(
                "SELECT payload FROM profiles WHERE kind=? AND id=? ORDER BY revision DESC LIMIT 1",
                (kind, id),
            ).fetchone()
        else:
            row = self.db.execute(
                "SELECT payload FROM profiles WHERE kind=? AND id=? AND revision=?",
                (kind, id, revision),
            ).fetchone()
        if not row:
            raise ValueError("PROFILE_NOT_FOUND")
        return json.loads(row[0])

    def save_profile(self, kind, payload):
        self.db.execute(
            "INSERT INTO profiles VALUES(?,?,?,?)",
            (kind, payload["id"], payload["revision"], json.dumps(payload)),
        )

    # Personal access tokens for the assistant ------------------------------

    TOKEN_TOUCH_NS = 60_000_000_000

    def create_token(self, user_id, name):
        """Create a token; the secret is returned once and only its hash is kept."""

        name = str(name or "").strip()
        if not 1 <= len(name) <= 60:
            raise ValueError("TOKEN_NAME_INVALID")
        token_id = secrets.token_hex(8)
        secret = "rp_" + secrets.token_urlsafe(32)
        created_ns = time.time_ns()
        self.db.execute(
            "INSERT INTO api_tokens(id,user_id,name,token_hash,created_ns) VALUES(?,?,?,?,?)",
            (token_id, user_id, name, token_hash(secret), created_ns),
        )
        return {"id": token_id, "name": name, "token": secret, "created_ns": created_ns}

    def tokens(self, user_id):
        return [
            {
                "id": row["id"],
                "name": row["name"],
                "created_ns": row["created_ns"],
                "last_used_ns": row["last_used_ns"],
                "revoked": bool(row["revoked"]),
            }
            for row in self.db.execute(
                "SELECT * FROM api_tokens WHERE user_id=? ORDER BY created_ns", (user_id,)
            )
        ]

    def token(self, user_id, token_id):
        row = self.db.execute(
            "SELECT * FROM api_tokens WHERE id=? AND user_id=?", (token_id, user_id)
        ).fetchone()
        if not row:
            raise ValueError("TOKEN_NOT_FOUND")
        return {
            "id": row["id"],
            "name": row["name"],
            "created_ns": row["created_ns"],
            "last_used_ns": row["last_used_ns"],
            "revoked": bool(row["revoked"]),
        }

    def revoke_token(self, user_id, token_id):
        if not self.db.execute(
            "UPDATE api_tokens SET revoked=1 WHERE id=? AND user_id=?", (token_id, user_id)
        ).rowcount:
            raise ValueError("TOKEN_NOT_FOUND")

    def token_principal(self, secret):
        """The enabled user behind a valid token, as the assistant acts for them."""

        if not isinstance(secret, str) or not secret.startswith("rp_") or len(secret) > 200:
            return None
        row = self.db.execute(
            """SELECT t.id token_id, t.name token_name, t.last_used_ns, u.id user_id,
                      u.username, u.role
               FROM api_tokens t JOIN users u ON u.id=t.user_id
               WHERE t.token_hash=? AND t.revoked=0 AND u.enabled=1""",
            (token_hash(secret),),
        ).fetchone()
        if not row:
            return None
        now = time.time_ns()
        if row["last_used_ns"] is None or now - row["last_used_ns"] > self.TOKEN_TOUCH_NS:
            with self.db:
                self.db.execute(
                    "UPDATE api_tokens SET last_used_ns=? WHERE id=?", (now, row["token_id"])
                )
        return {
            "id": row["user_id"],
            "user_id": row["user_id"],
            "username": row["username"],
            "role": row["role"],
            "token_id": row["token_id"],
            "token_name": row["token_name"],
            "session": None,
            "via_assistant": True,
            "actor": f"{row['username']} [{row['token_name']}]",
        }

    def close(self):
        self.db.close()
