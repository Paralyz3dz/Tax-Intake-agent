"""Concurrency (docs/perf.md): the load-test switch, and interviews that do not wait on each other."""
from pathlib import Path
from unittest.mock import patch

from src.app.interviews import InterviewService
from src.config import AppSettings
from src.llm.normalize import make_fake_normalizer


def _settings(**overrides) -> AppSettings:
    values = dict(llm_enabled=False, retrieval_enabled=False, interview_db_path=Path(":memory:"),
                  interview_database_url=None, guide_evidence=Path("missing-guide-evidence.json"))
    return AppSettings(**(values | overrides))


def test_fake_note_reader_answers_by_fact_type_after_its_delay():
    reader = make_fake_normalizer(0.01)
    question = {"question": "?"}
    assert reader({"name": "x", "type": "bool"}, question, "free text") == "yes"
    assert reader({"name": "x", "type": "enum", "options": ["single", "married"]}, question, "free text") == "single"
    assert reader({"name": "x", "type": "money"}, question, "free text") == "1000"


def test_fake_note_reader_is_used_only_in_local_mode():
    with patch("src.app.interviews.app_settings", return_value=_settings(fake_llm_delay=1.5)):
        local = InterviewService.from_env()
    assert local.normalizer is not None and local.normalizer.__qualname__.startswith("make_fake_normalizer")
    with patch("src.app.interviews.app_settings", return_value=_settings(fake_llm_delay=1.5, public=True)):
        public = InterviewService.from_env()
    assert public.normalizer is None
