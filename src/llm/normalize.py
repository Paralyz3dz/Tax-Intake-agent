"""Let a model turn the assistant's free-text note into ONE plain value."""
from __future__ import annotations

import json

from src.llm.client import LLMUnavailable, chat_json, is_configured

SYSTEM = """You convert a tax assistant's note about a client's answer into one plain value.
Rules:
- Use only what the note says. Do not guess, do not calculate, do not give tax advice.
- bool  -> "yes" or "no"
- money -> digits only, e.g. "20000" ("about 20k" -> "20000")
- enum  -> exactly one of the allowed options
- list  -> comma-separated items, or "none"
- If the note does not clearly answer the question, return null.
Return JSON: {"value": "<string or null>", "reason": "<short reason>"}"""


def unreadable_message(fact_name: str, reason: str) -> str:
    """Message shown when no model could read the note (same for any reason), asking for the exact value."""
    return f"{fact_name}: could not read the note automatically ({reason}); please enter the value directly"


def make_normalizer(chat=None):
    """Make the model note reader, or None when no model is set up (rules only)."""
    if chat is None:
        if not is_configured():
            return None
        chat = chat_json

    def normalizer(fact: dict, question: dict, note: str) -> str:
        """Turn the note into one plain value like "yes" or "20000"; ValueError if it can't."""
        user = json.dumps({
            "fact": fact["name"],
            "type": fact["type"],
            "allowed_options": fact.get("options", []),
            "question_asked": question["question"],
            "assistant_note": note,
        }, ensure_ascii=False)
        try:
            result = chat(SYSTEM, user)
        except LLMUnavailable as exc:
            raise ValueError(unreadable_message(fact["name"], str(exc))) from None
        value = result.get("value")
        if value in (None, "", "null"):
            raise ValueError(f"{fact['name']}: the note does not clearly answer this question - "
                             f"{result.get('reason', 'please ask again')}")
        return str(value)

    return normalizer


def make_fake_normalizer(delay: float):
    """For load tests only: a fake note reader with a fixed delay and no network."""
    import time

    def normalizer(fact: dict, question: dict, note: str) -> str:
        time.sleep(delay)
        kind = fact["type"]
        if kind == "bool":
            return "yes"
        if kind == "enum":
            return fact["options"][0]
        if kind == "money":
            return "1000"
        return "none"

    return normalizer
