"""Days present in the U.S. for Form 8843 line 4a."""
from __future__ import annotations

from datetime import date, timedelta


def count_days_present(first_entry: date, trips: list[tuple[date, date]], year: int,
                       until: date | None = None) -> int:
    """Count days present; trips are checked (left, returned) pairs and until is the last day to count."""
    start = max(date(year, 1, 1), first_entry)
    end = min(date(year, 12, 31), until or date(year, 12, 31))
    if start > end:
        return 0
    days = (end - start).days + 1
    for left, back in trips:
        away_from = max(left + timedelta(days=1), start)
        away_to = min(back - timedelta(days=1), end)
        if away_from <= away_to:
            days -= (away_to - away_from).days + 1
    return days
