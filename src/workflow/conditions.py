"""The playbook condition format."""
from __future__ import annotations


def check(conditions: list[dict] | None, facts: dict) -> bool:
    """No conditions means True; an unknown fact means False, so follow-ups wait for their parent question."""
    if not conditions:
        return True
    for cond in conditions:
        actual = facts.get(cond["fact"])
        if actual is None or actual != cond["equals"]:
            return False
    return True
