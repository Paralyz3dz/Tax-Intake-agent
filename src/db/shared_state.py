"""State that every web worker must see, kept in the interview database."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from src.db.interview_store import InterviewStore

_PG_LOCK = 452190853  # lock id for these tables (the interview table uses 452190852)


class SharedState:
    def __init__(self, store: InterviewStore):
        self._store = store
        with self._transaction() as conn:
            for statement in (
                """CREATE TABLE IF NOT EXISTS llm_calls (
                       day TEXT NOT NULL, visitor TEXT NOT NULL, calls INTEGER NOT NULL,
                       PRIMARY KEY (day, visitor))""",
                """CREATE TABLE IF NOT EXISTS login_failures (
                       address TEXT NOT NULL, failed_at DOUBLE PRECISION NOT NULL)""",
                "CREATE INDEX IF NOT EXISTS login_failures_address ON login_failures (address, failed_at)",
                """CREATE TABLE IF NOT EXISTS chat_sessions (
                       session_id TEXT PRIMARY KEY, messages TEXT NOT NULL,
                       version INTEGER NOT NULL, updated_at TEXT NOT NULL)""",
            ):
                conn.execute(statement)

    @contextmanager
    def _transaction(self):
        """Transaction holding the write lock, so workers can't interleave a read-check-write."""
        with self._store._connection() as conn:
            if self._store._postgres_url:
                conn.execute("SELECT pg_advisory_xact_lock(%s)", (_PG_LOCK,))
            elif self._store._memory is None:
                conn.execute("BEGIN IMMEDIATE")
            yield conn

    def _execute(self, conn, query: str, params: tuple = ()):
        return self._store._execute(conn, query, params)

    def calls(self, day: str, visitor: str) -> int:
        with self._store._connection() as conn:
            row = self._execute(conn, "SELECT calls FROM llm_calls WHERE day = ? AND visitor = ?",
                                (day, visitor)).fetchone()
        return row[0] if row else 0

    def take_call(self, day: str, visitor: str, per_visitor: int, per_day: int) -> bool:
        """Count one call for visitor and for the site, or nothing if either cap is reached."""
        with self._transaction() as conn:
            for who in ("*", visitor):
                inserted = self._execute(conn, """INSERT INTO llm_calls (day, visitor, calls) VALUES (?, ?, 0)
                                                  ON CONFLICT (day, visitor) DO NOTHING""", (day, who)).rowcount
                if who == "*" and inserted:
                    self._execute(conn, "DELETE FROM llm_calls WHERE day < ?", (day,))  # first call of a new day
            site = self._execute(conn, """UPDATE llm_calls SET calls = calls + 1
                                          WHERE day = ? AND visitor = '*' AND calls < ?""", (day, per_day)).rowcount
            if not site:
                return False
            mine = self._execute(conn, """UPDATE llm_calls SET calls = calls + 1
                                          WHERE day = ? AND visitor = ? AND calls < ?""",
                                 (day, visitor, per_visitor)).rowcount
            if not mine:
                self._execute(conn, "UPDATE llm_calls SET calls = calls - 1 WHERE day = ? AND visitor = '*'", (day,))
                return False
            return True

    def recent_failures(self, address: str, since: float) -> int:
        with self._store._connection() as conn:
            return self._execute(conn, "SELECT COUNT(*) FROM login_failures WHERE address = ? AND failed_at >= ?",
                                 (address, since)).fetchone()[0]

    def add_failure(self, address: str, at: float, forget_before: float) -> None:
        with self._transaction() as conn:
            self._execute(conn, "DELETE FROM login_failures WHERE failed_at < ?", (forget_before,))
            self._execute(conn, "INSERT INTO login_failures (address, failed_at) VALUES (?, ?)", (address, at))

    def load_chat(self, session_id: str) -> tuple[str, int] | None:
        """(messages JSON, version), or None for an unknown or expired session."""
        with self._store._connection() as conn:
            row = self._execute(conn, "SELECT messages, version FROM chat_sessions WHERE session_id = ?",
                                (session_id,)).fetchone()
        return (row[0], row[1]) if row else None

    def save_chat(self, session_id: str, messages: str, version: int | None, keep_hours: float = 24) -> bool:
        """Create or update a chat session; False if another request saved it first. Old ones get cleaned up."""
        now = datetime.now(timezone.utc)
        stamp = now.isoformat(timespec="microseconds")
        with self._transaction() as conn:
            self._execute(conn, "DELETE FROM chat_sessions WHERE updated_at < ?",
                          ((now - timedelta(hours=keep_hours)).isoformat(timespec="microseconds"),))
            if version is None:
                return self._execute(conn, """INSERT INTO chat_sessions (session_id, messages, version, updated_at)
                                              VALUES (?, ?, 1, ?) ON CONFLICT (session_id) DO NOTHING""",
                                     (session_id, messages, stamp)).rowcount == 1
            return self._execute(conn, """UPDATE chat_sessions SET messages = ?, version = version + 1, updated_at = ?
                                          WHERE session_id = ? AND version = ?""",
                                 (messages, stamp, session_id, version)).rowcount == 1
