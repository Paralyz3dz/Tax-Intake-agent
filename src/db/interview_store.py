from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from threading import Lock

import psycopg

from src.workflow.state import State


@dataclass
class Interview:
    state: State
    output: dict
    documents: dict = field(default_factory=dict)
    conflicts: list = field(default_factory=list)
    version: int = 0

    def payload(self):
        return json.dumps({
            "state": self.state.to_dict(),
            "output": self.output,
            "documents": self.documents,
            "conflicts": self.conflicts,
        })


SQLITE_BUSY_TIMEOUT_MS = 10_000


class InterviewStore:
    """Interviews in SQLite (one file, or in memory for tests) or PostgreSQL.

    Thread safety: a file database opens one connection per operation, so threads never share one.
    WAL mode lets readers carry on while one request writes, and a writer that finds the file locked
    waits up to SQLITE_BUSY_TIMEOUT_MS instead of failing at once. The in-memory database has a single
    connection, used by one thread at a time.
    """

    def __init__(self, *, path=":memory:", postgres_url=None):
        self._postgres_url = postgres_url
        self._memory = None
        self._memory_lock = Lock()
        self._path = path
        if not postgres_url:
            if str(path) == ":memory:":
                self._memory = sqlite3.connect(":memory:", check_same_thread=False)
            else:
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                with self._connection() as conn:
                    conn.execute("PRAGMA journal_mode=WAL")
        with self._connection() as conn:
            if postgres_url:
                conn.execute("SELECT pg_advisory_xact_lock(452190852)")
            else:
                conn.execute("BEGIN IMMEDIATE")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS guided_interviews (
                    interview_id TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    status TEXT NOT NULL,
                    title TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    payload TEXT NOT NULL
                )
            """)
            if postgres_url:
                conn.execute("ALTER TABLE guided_interviews ADD COLUMN IF NOT EXISTS title TEXT")
            elif "title" not in {column[1] for column in conn.execute("PRAGMA table_info(guided_interviews)")}:
                conn.execute("ALTER TABLE guided_interviews ADD COLUMN title TEXT")
            conn.execute("""
                CREATE INDEX IF NOT EXISTS guided_interviews_owner_updated
                ON guided_interviews (owner, updated_at DESC, interview_id)
            """)

    @contextmanager
    def _connection(self):
        if self._postgres_url:
            with psycopg.connect(self._postgres_url, connect_timeout=10) as conn:
                yield conn
        elif self._memory is not None:
            with self._memory_lock, self._memory as conn:
                yield conn
        else:
            conn = sqlite3.connect(self._path, timeout=SQLITE_BUSY_TIMEOUT_MS / 1000)
            conn.execute(f"PRAGMA busy_timeout = {SQLITE_BUSY_TIMEOUT_MS}")
            try:
                with conn:
                    yield conn
            finally:
                conn.close()

    def _execute(self, conn, query, params):
        return conn.execute(query.replace("?", "%s") if self._postgres_url else query, params)

    def create(self, owner: str, interview: Interview):
        now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        with self._connection() as conn:
            self._execute(conn, """
                INSERT INTO guided_interviews
                (interview_id, owner, status, created_at, updated_at, version, payload)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (interview.state.interview_id, owner, interview.state.status, now, now,
                  interview.version, interview.payload()))

    def get(self, owner: str, interview_id: str) -> Interview | None:
        with self._connection() as conn:
            row = self._execute(conn, """
                SELECT payload, version FROM guided_interviews
                WHERE owner = ? AND interview_id = ?
            """, (owner, interview_id)).fetchone()
        if row is None:
            return None
        payload, version = row
        data = json.loads(payload)
        data["state"] = State.from_dict(data["state"])
        return Interview(**data, version=version)

    def list(self, owner: str) -> list[dict]:
        with self._connection() as conn:
            rows = self._execute(conn, """
                SELECT interview_id, status, created_at, updated_at, title
                FROM guided_interviews WHERE owner = ?
                ORDER BY updated_at DESC, interview_id
            """, (owner,)).fetchall()
        return [
            {"interview_id": interview_id, "status": status, "created_at": created_at, "updated_at": updated_at,
             "title": title}
            for interview_id, status, created_at, updated_at, title in rows
        ]

    def rename(self, owner: str, interview_id: str, title: str) -> bool:
        with self._connection() as conn:
            cursor = self._execute(conn, """
                UPDATE guided_interviews SET title = ?
                WHERE owner = ? AND interview_id = ?
            """, (title, owner, interview_id))
            return cursor.rowcount == 1

    def delete(self, owner: str, interview_id: str) -> bool:
        with self._connection() as conn:
            cursor = self._execute(
                conn, "DELETE FROM guided_interviews WHERE owner = ? AND interview_id = ?", (owner, interview_id),
            )
            return cursor.rowcount == 1

    def delete_by_id(self, interview_id: str) -> bool:
        """Delete one interview whoever owns it (preparer); False if there was none."""
        with self._connection() as conn:
            cursor = self._execute(conn, "DELETE FROM guided_interviews WHERE interview_id = ?", (interview_id,))
            return cursor.rowcount == 1

    def save(self, owner: str, interview: Interview) -> bool:
        now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        with self._connection() as conn:
            cursor = self._execute(conn, """
                UPDATE guided_interviews
                SET status = ?, updated_at = ?, version = version + 1, payload = ?
                WHERE owner = ? AND interview_id = ? AND version = ?
            """, (interview.state.status, now, interview.payload(), owner, interview.state.interview_id,
                  interview.version))
            return cursor.rowcount == 1

    def delete_not_updated_since(self, cutoff: datetime) -> int:
        """Delete interviews whose last change is before cutoff (data retention); returns how many.

        updated_at is stored as a UTC ISO string, so comparing the strings compares the times.
        """
        with self._connection() as conn:
            cursor = self._execute(conn, "DELETE FROM guided_interviews WHERE updated_at < ?",
                                   (cutoff.astimezone(timezone.utc).isoformat(timespec="microseconds"),))
            return cursor.rowcount

    def list_all(self, status: str | None = None, limit: int = 100) -> "list[dict]":
        """Interviews of every owner, newest first, for the preparer review page."""
        query = "SELECT interview_id, owner, status, created_at, updated_at, title, payload FROM guided_interviews"
        params: tuple = ()
        if status:
            query += " WHERE status = ?"
            params = (status,)
        query += " ORDER BY updated_at DESC, interview_id LIMIT ?"
        with self._connection() as conn:
            rows = self._execute(conn, query, params + (limit,)).fetchall()
        return [
            {"interview_id": interview_id, "owner": owner, "status": status, "created_at": created_at,
             "updated_at": updated_at, "title": title, "state": json.loads(payload)["state"]}
            for interview_id, owner, status, created_at, updated_at, title, payload in rows
        ]

    def find(self, interview_id: str) -> dict | None:
        """Owner and timestamps of one interview, whoever owns it (preparer review)."""
        with self._connection() as conn:
            row = self._execute(conn, """
                SELECT owner, created_at, updated_at, title FROM guided_interviews WHERE interview_id = ?
            """, (interview_id,)).fetchone()
        if row is None:
            return None
        owner, created_at, updated_at, title = row
        return {"owner": owner, "created_at": created_at, "updated_at": updated_at, "title": title}
