"""The one place the web service reads its settings from the environment (.env)."""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def _env(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return default


def _switch(name: str, default: bool = True) -> bool:
    return _env(name, default="on" if default else "off").lower() not in {"off", "0", "false", "no"}


def _int(name: str, default: int) -> int:
    raw = _env(name)
    try:
        value = int(raw) if raw else default
    except ValueError:
        raise ValueError(f"{name} must be a whole number (got {raw!r})") from None
    if value < 0:
        raise ValueError(f"{name} must not be negative (got {value})")
    return value


def _positive(name: str, default: int) -> int:
    value = _int(name, default)
    if value < 1:
        raise ValueError(f"{name} must be at least 1 (got {value})")
    return value


def _seconds(name: str, default: float) -> float:
    raw = _env(name)
    try:
        value = float(raw) if raw else default
    except ValueError:
        raise ValueError(f"{name} must be a number of seconds (got {raw!r})") from None
    if value <= 0:
        raise ValueError(f"{name} must be more than 0 (got {value})")
    return value


@dataclass(frozen=True)
class LLMSettings:
    api_key: str
    base_url: str | None
    model: str
    extract_model: str
    temperature: float
    timeout_seconds: float = 30.0

    @property
    def provider(self) -> str:
        """"openai" for api.openai.com, "custom" for anything else (never shows the URL or key)."""
        if not self.base_url or self.base_url.rstrip("/").startswith("https://api.openai.com"):
            return "openai"
        return "custom"

    @property
    def configured(self) -> bool:
        """A key, or a self-hosted server that needs none."""
        return bool(self.api_key or self.base_url)

    @property
    def client_key(self) -> str:
        """What to hand the SDK: it refuses an empty key even for servers that ignore it."""
        return self.api_key or "not-needed"


def llm_settings() -> LLMSettings:
    load_dotenv(ROOT / ".env")
    model = _env("LLM_MODEL", "OPENAI_MODEL", default="gpt-4o-mini")
    return LLMSettings(
        api_key=_env("LLM_API_KEY", "OPENAI_API_KEY"),
        base_url=_env("LLM_BASE_URL", "OPENAI_BASE_URL") or None,
        model=model,
        extract_model=_env("LLM_EXTRACT_MODEL", "OPENAI_EXTRACT_MODEL", default=model),
        temperature=float(_env("LLM_TEMPERATURE", "OPENAI_TEMPERATURE", default="0.5")),
        timeout_seconds=_seconds("LLM_TIMEOUT_SECONDS", 30.0),
    )


@dataclass(frozen=True)
class AppSettings:
    llm_enabled: bool
    retrieval_enabled: bool
    interview_db_path: Path
    interview_database_url: str | None
    guide_evidence: Path
    public: bool = False
    preparers: dict[str, str] = field(default_factory=dict)
    invite_codes: tuple[str, ...] = ()
    session_secret: str = ""
    llm_calls_per_visitor: int = 200
    llm_calls_per_day: int = 2000
    retention_days: int = 0
    fake_llm_delay: float = 0.0
    llm_max_concurrency: int = 8
    llm_queue_timeout: float = 10.0
    thread_pool_size: int = 40
    staging_dir: Path | None = None


def _accounts(raw: str) -> dict[str, str]:
    """"alice:hash, bob:hash" -> {"alice": "hash", "bob": "hash"} (hashes contain no colon)."""
    accounts = {}
    for entry in filter(None, (part.strip() for part in raw.split(","))):
        name, sep, hashed = entry.partition(":")
        if not sep or not name.strip() or not hashed.strip():
            raise ValueError("TAX_AGENT_PREPARERS entries must look like name:hash "
                             "(create a hash with: python -m src.app.auth hash)")
        accounts[name.strip()] = hashed.strip()
    return accounts


def _staging_dir() -> Path:
    explicit = _env("TAX_AGENT_STAGING_DIR")
    if explicit:
        return Path(explicit)
    database = Path(_env("TAX_AGENT_INTERVIEW_DB_PATH", default=str(ROOT / "logs" / "interviews.sqlite3")))
    return database.parent / "staged"


def app_settings() -> AppSettings:
    load_dotenv(ROOT / ".env")
    return AppSettings(
        public=_env("TAX_AGENT_MODE", default="local").lower() == "public",
        preparers=_accounts(_env("TAX_AGENT_PREPARERS")),
        invite_codes=tuple(filter(None, (c.strip() for c in _env("TAX_AGENT_INVITE_CODES").split(",")))),
        session_secret=_env("TAX_AGENT_SESSION_SECRET"),
        llm_calls_per_visitor=_int("TAX_AGENT_LLM_CALLS_PER_VISITOR", 200),
        llm_calls_per_day=_int("TAX_AGENT_LLM_CALLS_PER_DAY", 2000),
        retention_days=_int("TAX_AGENT_RETENTION_DAYS", 0),
        guide_evidence=Path(_env("TAX_AGENT_GUIDE_EVIDENCE",
                                 default=str(ROOT / "data" / "processed" / "guide_evidence.json"))),
        llm_enabled=_switch("TAX_AGENT_LLM"),
        retrieval_enabled=_switch("TAX_AGENT_RETRIEVAL"),
        interview_db_path=Path(_env("TAX_AGENT_INTERVIEW_DB_PATH", default=str(ROOT / "logs" / "interviews.sqlite3"))),
        interview_database_url=_env("TAX_AGENT_INTERVIEW_DATABASE_URL") or None,
        fake_llm_delay=_seconds("TAX_AGENT_FAKE_LLM_DELAY", 0.0) if _env("TAX_AGENT_FAKE_LLM_DELAY") else 0.0,
        llm_max_concurrency=_positive("LLM_MAX_CONCURRENCY", 8),
        llm_queue_timeout=_seconds("LLM_QUEUE_TIMEOUT_SECONDS", 10.0),
        thread_pool_size=_positive("TAX_AGENT_THREAD_POOL_SIZE", 40),
        staging_dir=_staging_dir(),
    )
