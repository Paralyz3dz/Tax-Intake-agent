"""A daily cap on model calls, per visitor and for the whole site."""
from __future__ import annotations

from contextvars import ContextVar
from datetime import datetime, timezone
from threading import Lock
import time

from src.llm.client import LLMUnavailable

current_visitor: ContextVar[str] = ContextVar("current_visitor", default="anonymous")


class DailyBudget:
    def __init__(self, per_visitor: int, per_day: int, clock=time.time):
        self.per_visitor = per_visitor
        self.per_day = per_day
        self._clock = clock
        self._lock = Lock()
        self._day: str | None = None
        self._total = 0
        self._by_visitor: dict[str, int] = {}

    def _roll_day(self) -> None:
        """Start counting again at 0 when the UTC date changes (call with the lock held)."""
        today = datetime.fromtimestamp(self._clock(), timezone.utc).date().isoformat()
        if today != self._day:
            self._day, self._total, self._by_visitor = today, 0, {}

    def allows(self, visitor: str) -> bool:
        """Whether visitor could make one more call now, without counting it."""
        with self._lock:
            self._roll_day()
            return self._total < self.per_day and self._by_visitor.get(visitor, 0) < self.per_visitor

    def take(self, visitor: str) -> bool:
        """Count one call for the visitor; returns False (and counts nothing) if a cap is hit."""
        with self._lock:
            self._roll_day()
            used = self._by_visitor.get(visitor, 0)
            if self._total >= self.per_day or used >= self.per_visitor:
                return False
            self._total += 1
            self._by_visitor[visitor] = used + 1
            return True

    def charge(self) -> None:
        """The call guard: count one call for current_visitor, or raise LLMUnavailable."""
        if not self.take(current_visitor.get()):
            raise LLMUnavailable("daily model limit reached")


class SharedDailyBudget:
    """DailyBudget whose counts are kept in the database, shared by all worker processes."""

    def __init__(self, shared, per_visitor: int, per_day: int, clock=time.time):
        self._shared = shared
        self.per_visitor = per_visitor
        self.per_day = per_day
        self._clock = clock

    def _today(self) -> str:
        return datetime.fromtimestamp(self._clock(), timezone.utc).date().isoformat()

    def allows(self, visitor: str) -> bool:
        day = self._today()
        return (self._shared.calls(day, "*") < self.per_day
                and self._shared.calls(day, visitor) < self.per_visitor)

    def take(self, visitor: str) -> bool:
        return self._shared.take_call(self._today(), visitor, self.per_visitor, self.per_day)

    def charge(self) -> None:
        if not self.take(current_visitor.get()):
            raise LLMUnavailable("daily model limit reached")


_budget: DailyBudget | SharedDailyBudget | None = None
_budget_lock = Lock()


def use_shared_budget(shared) -> SharedDailyBudget:
    """Web service startup: count calls in the database instead of this process's memory."""
    global _budget
    from src.config import app_settings
    s = app_settings()
    with _budget_lock:
        _budget = SharedDailyBudget(shared, s.llm_calls_per_visitor, s.llm_calls_per_day)
        return _budget


def get_budget() -> DailyBudget | SharedDailyBudget:
    """This process's budget, created from settings on first use."""
    global _budget
    with _budget_lock:
        if _budget is None:
            from src.config import app_settings
            s = app_settings()
            _budget = DailyBudget(s.llm_calls_per_visitor, s.llm_calls_per_day)
        return _budget
