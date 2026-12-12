"""The web app as the end-to-end tests see it. Started by tests/e2e/flow.py, not by hand."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

INVITE_CODE = "e2e-demo"
PREPARER_NAME = "demo-preparer"
PREPARER_PASSWORD = "fictional-e2e-password"


def keyword_reader(fact: dict, question: dict, note: str) -> str:
    """Fake model: picks out yes/no, an F-1/J-1/M-1/Q-1 visa, or an amount; ValueError if it can't."""
    text = note.lower()
    if fact["type"] == "bool":
        return "no" if re.search(r"\b(no|not|never|nope)\b", text) else "yes"
    if fact["type"] == "enum":
        visa = re.search(r"\b([fjmq])-?1\b", text)
        if visa and f"{visa.group(1)}_visa" in fact["options"]:
            return f"{visa.group(1)}_visa"
        for option in fact["options"]:
            if option.replace("_", " ") in text:
                return option
    if fact["type"] == "money":
        amount = re.search(r"\d[\d,]*", text)
        if amount:
            return amount.group(0).replace(",", "")
    raise ValueError(f"{fact['name']}: the note does not clearly answer this question")


def configure(data: Path) -> None:
    from src.app.auth import hash_password
    os.environ.update({
        "TAX_AGENT_MODE": "public",
        "TAX_AGENT_SESSION_SECRET": "e2e-" + "s" * 40,
        "TAX_AGENT_PREPARERS": f"{PREPARER_NAME}:{hash_password(PREPARER_PASSWORD, iterations=1_000)}",
        "TAX_AGENT_INVITE_CODES": INVITE_CODE,
        "TAX_AGENT_RETRIEVAL": "off",
        "TAX_AGENT_LLM": "on",
        "TAX_AGENT_INTERVIEW_DB_PATH": str(data / "interviews.sqlite3"),
        "TAX_AGENT_STAGING_DIR": str(data / "staged"),
        "TAX_AGENT_RETENTION_DAYS": "0",
    })

    import src.app.api as api
    import src.llm.client as client
    import src.llm.normalize as normalize
    from src.llm.client import LLMUnavailable

    def no_model(*args, **kwargs):
        raise LLMUnavailable("no model in end-to-end tests")

    def no_agent():
        raise RuntimeError("no chat agent in end-to-end tests")

    normalize.make_normalizer = lambda chat=None: keyword_reader
    client.chat_json = no_model  # tax questions and document reading fall back like when the model is down
    api.create_tax_agent = no_agent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    configure(args.data)
    import uvicorn
    from src.app.api import app
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
