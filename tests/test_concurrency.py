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


# --- Different interviews do not wait on each other; one interview's writes never get lost ---

import threading  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402

from src.app.interviews import InterviewClosed  # noqa: E402


def no_search(query):
    return {"matches": []}


class GatedReader:
    """A note reader that, for notes containing "slow", blocks until released. Records every call."""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = []

    def __call__(self, fact, question, note):
        self.calls.append(note)
        if "slow" in note:
            self.entered.set()
            assert self.release.wait(5), "test never released the reader"
        return {"bool": "yes", "money": "1000"}.get(fact["type"]) or fact["options"][0]


def _run(target, *args, **kwargs):
    box = {}

    def work():
        try:
            box["result"] = target(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - handed back to the test
            box["error"] = exc
    thread = threading.Thread(target=work)
    thread.start()
    return thread, box


def test_a_slow_model_call_does_not_hold_up_another_interview():
    reader = GatedReader()
    svc = InterviewService(search=no_search, normalizer=reader)
    first = svc.start("ca_w2_side_gig", owner="a")["state"]["interview_id"]
    second = svc.start("ca_w2_side_gig", owner="b")["state"]["interview_id"]

    slow, box = _run(svc.answer, first, "slow: not married", owner="a")
    assert reader.entered.wait(5)
    started = time.perf_counter()
    out = svc.answer(second, "she is not married", owner="b")["output"]
    assert time.perf_counter() - started < 1.0  # finished while the first model call is still running
    assert out["type"] == "question" and slow.is_alive()

    reader.release.set()
    slow.join(5)
    assert box["result"]["output"]["type"] == "question"
    assert svc._locks == {}  # lock entries are dropped once no request uses them


def test_a_write_made_during_a_model_call_is_kept():
    """A note saved while an answer waits on the model: the answer is redone on top of it, nothing lost."""
    reader = GatedReader()
    svc = InterviewService(search=no_search, normalizer=reader)
    iid = svc.start("ca_w2_side_gig")["state"]["interview_id"]

    answering, box = _run(svc.answer, iid, "slow: not married")
    assert reader.entered.wait(5)
    svc.add_note(iid, "client mentioned rideshare driving")
    reader.release.set()
    answering.join(5)

    assert "error" not in box
    history = svc.get(iid)["history"]
    assert [entry.get("note") for entry in history if "note" in entry] == ["client mentioned rideshare driving"]
    assert [entry["answer_text"] for entry in history if "answer_text" in entry] == ["slow: not married"]
    assert reader.calls == ["slow: not married", "slow: not married"]  # redone once on the newer copy


def test_two_answers_to_the_same_question_one_wins_the_other_is_told():
    reader = GatedReader()
    svc = InterviewService(search=no_search, normalizer=reader)
    start = svc.start("ca_w2_side_gig")
    iid, question = start["state"]["interview_id"], start["output"]["question_id"]

    first, first_box = _run(svc.answer, iid, "slow: single", question)
    assert reader.entered.wait(5)
    svc.answer(iid, "single", question)  # rules read it: saved while the first waits on the model
    reader.release.set()
    first.join(5)

    assert isinstance(first_box.get("error"), InterviewClosed)
    assert "current question changed" in str(first_box["error"])
    assert [entry["answer_text"] for entry in svc.get(iid)["history"] if "answer_text" in entry] == ["single"]


def test_a_second_conflict_gives_the_existing_error(monkeypatch):
    svc = InterviewService(search=no_search)
    iid = svc.start("ca_w2_side_gig")["state"]["interview_id"]
    monkeypatch.setattr(svc._store, "save", lambda owner, interview: False)
    with pytest.raises(InterviewClosed, match="The interview changed"):
        svc.answer(iid, "single")


def test_when_every_model_slot_is_busy_answers_fall_back_to_rules():
    reader = GatedReader()
    svc = InterviewService(search=no_search, normalizer=reader, model_slots=1, model_queue_timeout=0.05)
    first = svc.start("ca_w2_side_gig", owner="a")["state"]["interview_id"]
    second = svc.start("ca_w2_side_gig", owner="b")["state"]["interview_id"]

    busy, _ = _run(svc.answer, first, "slow: not married", owner="a")
    assert reader.entered.wait(5)
    out = svc.answer(second, "she is not married", owner="b")["output"]
    assert out["type"] == "error"
    assert "too many requests at once" in out["message"] and "enter the value directly" in out["message"]
    assert svc.answer(second, "single", owner="b")["output"]["type"] == "question"  # exact answers still work
    reader.release.set()
    busy.join(5)


def test_sqlite_file_uses_wal(tmp_path):
    from src.db.interview_store import InterviewStore
    store = InterviewStore(path=tmp_path / "interviews.sqlite3")
    with store._connection() as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 10_000


def test_thread_pool_size_comes_from_settings_and_oversized_uploads_stop_early():
    from unittest.mock import MagicMock

    from anyio import to_thread
    from fastapi.testclient import TestClient

    from src.app.api import MAX_UPLOAD_BYTES, app

    with patch("src.app.api.app_settings", return_value=_settings(thread_pool_size=64)), \
         patch("src.app.api.create_tax_agent", return_value=MagicMock()), \
         patch.object(InterviewService, "from_env", classmethod(lambda cls: cls(search=no_search))), \
         TestClient(app) as http:
        assert http.portal.call(lambda: to_thread.current_default_thread_limiter().total_tokens) == 64
        response = http.post("/api/v1/interview-documents", content=b"x", headers={
            "content-type": "multipart/form-data; boundary=x", "content-length": str(MAX_UPLOAD_BYTES + 1)})
        assert response.status_code == 413
