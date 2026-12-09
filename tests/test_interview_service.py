"""Interview service + model normalizer, without FastAPI, DB, Ollama or OpenAI."""
import json
import sqlite3
from time import monotonic

import pytest

from src.app.interviews import (InterviewClosed, InterviewNotFound, InterviewService, StagedDocument,
                                list_playbooks, review_stats)
from src.db.interview_store import InterviewStore
from src.llm.interview_qa import ANSWER, CLASSIFY, NO_EVIDENCE, REVIEW, respond_to_question
from src.llm.normalize import make_normalizer


def no_search(query):
    """Stub search: one fake Pub 17 passage for any query."""
    return {"matches": [{"citation": "Pub 17 (stub)", "text": "passage for " + query}]}


@pytest.mark.parametrize("matches", [[], [{"citation": "Pub 17", "text": "A retrieved passage."}]])
def test_tax_question_on_list_input_requires_supported_sources(matches):
    guide = {"fact": "forms", "input_type": "list", "options": [], "question": "Which forms did you receive?"}

    def chat(system, user):
        if system == CLASSIFY:
            return {"kind": "tax_question", "search_query": "Form 1099-K"}
        assert system == REVIEW
        return {"answer": "Unsupported answer", "sources": [2]}

    result = respond_to_question(chat, lambda query: {"matches": matches}, guide, "What is Form 1099-K?", 2025)
    assert result == {"answer": NO_EVIDENCE, "citations": []}


@pytest.mark.parametrize("empty_first_search", [False, True])
def test_tax_question_checks_combined_evidence_and_stops_when_answered(empty_first_search):
    guide = {"fact": "forms", "input_type": "list", "options": [], "question": "Which forms did you receive?"}
    first = {"citation": "IRS Publication 17", "text": "Evidence about the general rule."}
    second = {"citation": "IRS Publication 17", "text": "Evidence about an exception."}
    searches = []

    def search(query):
        searches.append(query)
        return {"matches": ([] if empty_first_search else [first]) if len(searches) == 1 else [first, second]}

    def chat(system, user):
        if system == CLASSIFY:
            return {"kind": "tax_question", "search_query": "general rule"}
        assert system == REVIEW
        request = json.loads(user)
        assert request["previous_queries"] == searches
        if len(searches) == 1:
            return {"answer": None, "sources": [], "next_query": "rule exception"}
        assert request["passages"] == {"1": first, "2": second}
        return {"answer": "The general rule has an exception.", "sources": [1, "2", 1]}

    result = respond_to_question(chat, search, guide, "Is there an exception?", 2025)
    assert searches == ["general rule", "rule exception"]
    assert result == {"answer": "The general rule has an exception.", "citations": [first, second]}


@pytest.mark.parametrize(("duplicate", "expected_searches"), [(True, 1), (False, 3)])
def test_tax_question_bounds_follow_up_searches(duplicate, expected_searches):
    guide = {"fact": "forms", "input_type": "list", "options": [], "question": "Which forms did you receive?"}
    searches, prompts = [], []

    def search(query):
        searches.append(query)
        return no_search(query)

    def chat(system, user):
        prompts.append(system)
        if system == CLASSIFY:
            return {"kind": "tax_question", "search_query": "Tax rule"}
        return {"answer": None, "sources": [], "next_query": " tax  rule? " if duplicate else f"exception {len(searches)}"}

    assert respond_to_question(chat, search, guide, "Is there an exception?", 2025) == {
        "answer": NO_EVIDENCE, "citations": [],
    }
    assert len(searches) == expected_searches
    assert prompts == ([CLASSIFY, REVIEW] if duplicate else [CLASSIFY, REVIEW, REVIEW, ANSWER])


def test_tax_question_keeps_evidence_when_follow_up_retrieval_fails():
    guide = {"fact": "forms", "input_type": "list", "options": [], "question": "Which forms did you receive?"}

    def search(query):
        if query == "Exception":
            raise RuntimeError("search unavailable")
        return no_search(query)

    def chat(system, user):
        if system == CLASSIFY:
            return {"kind": "tax_question", "search_query": "General rule"}
        if system == REVIEW:
            return {"answer": None, "sources": [], "next_query": "Exception"}
        assert system == ANSWER
        assert json.loads(user)["passages"] == {"1": no_search("General rule")["matches"][0]}
        return {"answer": None, "sources": []}

    assert respond_to_question(chat, search, guide, "Is there an exception?", 2025) == {
        "answer": NO_EVIDENCE, "citations": [],
    }


def test_playbooks_are_listed():
    """All playbook folders are offered as scenarios."""
    ids = [p["id"] for p in list_playbooks()]
    assert {"ca_w2_side_gig", "ca_w2_family", "ca_retiree", "ca_rental"} <= set(ids)


def test_full_interview_then_preparer_approves():
    """Service: start, invalid answer, answers to the summary; closed interviews reject answers; the preparer can decide once."""
    svc = InterviewService(search=no_search)
    r = svc.start("ca_w2_side_gig")
    iid = r["state"]["interview_id"]
    q = r["output"]
    assert q["type"] == "question" and q["input_type"] == "enum" and "single" in q["options"]
    assert q["step_number"] == 1 and q["citations"][0]["citation"] == "Pub 17 (stub)"

    assert svc.answer(iid, "divorced")["output"]["type"] == "error"
    assert svc.answer(iid, "single")["output"]["input_type"] == "bool"
    svc.answer(iid, "yes")
    r = svc.answer(iid, "12,000")
    assert r["output"]["type"] == "summary"
    assert r["state"]["status"] == "in_progress"

    with pytest.raises(InterviewClosed):
        svc.answer(iid, "yes")
    assert svc.submit_for_review(iid)["state"]["status"] == "waiting_for_preparer"
    assert svc.decide(iid, approve=True, note="ok")["state"]["status"] == "approved"
    with pytest.raises(InterviewClosed):
        svc.decide(iid, approve=False)
    decision = svc.get(iid)["history"][-1]
    assert decision.pop("at") and decision == {"decision": "approved", "note": "ok"}


def test_unknown_ids_and_scenarios():
    """Unknown interview ids and unknown scenarios raise errors."""
    svc = InterviewService(search=no_search)
    with pytest.raises(InterviewNotFound):
        svc.answer("nope", "yes")
    with pytest.raises(ValueError):
        svc.start("not_a_playbook")


def test_search_results_are_cached():
    """Showing the same question again does not run retrieval a second time."""
    calls = []
    def counting(q):
        """Stub search that records each query it receives."""
        calls.append(q)
        return {"matches": []}
    svc = InterviewService(search=counting)
    iid = svc.start("ca_w2_side_gig")["state"]["interview_id"]
    svc.answer(iid, "divorced")
    assert len(calls) == 1


def test_real_search_receives_question_context_and_retries_fallback(monkeypatch):
    calls = []

    def search(query, *, question):
        calls.append((query, question))
        return {"matches": [], "rerank_fallback": len(calls) == 1}

    monkeypatch.setattr("src.workflow.engine._default_search", search)
    service = InterviewService()
    started = service.start("ca_w2_side_gig")
    interview_id = started["state"]["interview_id"]
    service.answer(interview_id, "divorced")
    service.answer(interview_id, "divorced")
    assert len(calls) == 2
    query, question = calls[0]
    assert query == question["retrieval_query"]
    assert question["question"] == started["output"]["question"]
    assert question["why_ask"] == started["output"]["why_ask"]


def fake_chat(value, reason="ok"):
    """Build a stub model that always answers with this value and reason."""
    return lambda system, user: {"value": value, "reason": reason}


def test_free_text_is_read_by_model_and_validated():
    """A free-text note is turned into a valid value by the model."""
    svc = InterviewService(search=no_search, normalizer=make_normalizer(chat=fake_chat("married_joint")))
    iid = svc.start("ca_w2_side_gig")["state"]["interview_id"]
    r = svc.answer(iid, "she's married and they file together")
    assert r["state"]["facts"]["filing_status"] == "married_joint"
    assert r["state"]["last_parsed_by"] == "model"


def test_exact_answers_never_call_the_model():
    """Exact answers are parsed by rules; the model is never called."""
    def must_not_run(system, user):
        """Stub model that fails the test if it is ever called."""
        raise AssertionError("model called for an exact answer")
    svc = InterviewService(search=no_search, normalizer=make_normalizer(chat=must_not_run))
    iid = svc.start("ca_w2_side_gig")["state"]["interview_id"]
    assert svc.answer(iid, "single")["state"]["last_parsed_by"] == "rules"


def test_invalid_model_output_is_rejected():
    """A model proposal outside the allowed options is rejected; no fact is written."""
    svc = InterviewService(search=no_search, normalizer=make_normalizer(chat=fake_chat("divorced")))
    iid = svc.start("ca_w2_side_gig")["state"]["interview_id"]
    r = svc.answer(iid, "it's complicated")
    assert r["output"]["type"] == "error"
    assert r["state"]["facts"] == {}


def test_model_says_unclear():
    """When the model says the note is unclear, the assistant sees its reason as an error."""
    svc = InterviewService(search=no_search, normalizer=make_normalizer(chat=fake_chat(None, "note is about rent")))
    iid = svc.start("ca_w2_side_gig")["state"]["interview_id"]
    r = svc.answer(iid, "they pay rent")
    assert r["output"]["type"] == "error" and "note is about rent" in r["output"]["message"]


def test_no_api_key_means_no_normalizer(monkeypatch):
    """Without an API key there is no normalizer (rules only)."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("src.llm.normalize.is_configured", lambda: False)
    assert make_normalizer() is None


def test_intake_with_priority_from_the_service():
    """The service lists the intake with its sections and starts it with a priority."""
    intake = [p for p in list_playbooks() if p["id"] == "intake"][0]
    assert any(s["id"] == "side_gig" for s in intake["sections"])
    svc = InterviewService(search=no_search)
    r = svc.start("intake", ["side_gig"])
    assert r["output"]["fact"] == "has_self_employment"
    assert r["state"]["priority"] == ["side_gig"]
    with pytest.raises(ValueError):
        svc.start("intake", ["bogus"])



def test_saved_interview_resumes_after_service_restart(tmp_path):
    database = tmp_path / "interviews.sqlite3"
    owner = "original-browser"
    first = InterviewService(search=no_search, store=InterviewStore(path=database))
    initial = first.start("ca_w2_side_gig", owner=owner)
    iid = initial["state"]["interview_id"]
    first.answer(iid, "single", initial["output"]["question_id"], owner=owner)
    first.start("ca_retiree", owner=owner)

    restarted = InterviewService(search=no_search, store=InterviewStore(path=database))
    rows = restarted.list(owner)
    assert len(rows) == 2
    assert rows[-1]["interview_id"] == iid
    assert set(rows[-1]) == {"interview_id", "status", "created_at", "updated_at", "title"}
    assert restarted.list("another-browser") == []
    with pytest.raises(InterviewNotFound):
        restarted.get(iid, owner="another-browser")

    saved = restarted.get(iid, owner=owner)
    assert saved["turns"] == [{"question": initial["output"]["question"], "answer": "single"}]
    assert saved["output"]["fact"] == "has_side_income"
    restarted.answer(iid, "yes", saved["output"]["question_id"], owner=owner)
    restarted.answer(iid, "12000", owner=owner)
    assert first.get(iid, owner=owner)["output"]["status"] == "in_progress"
    restarted.submit_for_review(iid, owner=owner)
    restarted.decide(iid, approve=True, note="Reviewed", owner=owner)

    final = first.get(iid, owner=owner)
    assert first.list(owner)[0]["interview_id"] == iid
    assert final["output"]["type"] == "summary"
    assert final["output"]["status"] == "approved"
    decision = final["history"][-1]
    assert decision.pop("at") and decision == {"decision": "approved", "note": "Reviewed"}


def test_saved_attachments_can_be_kept_or_removed_after_restart(tmp_path, monkeypatch):
    database = tmp_path / "interviews.sqlite3"
    first = InterviewService(search=no_search, document_chat=lambda: None, store=InterviewStore(path=database))
    monkeypatch.setattr(
        "src.app.interviews.extract_document_facts",
        lambda *args: [{"name": "intake.txt", "facts": {"filing_status": "single"}}],
    )
    staged = first.stage_documents("ca_w2_side_gig", [("intake.txt", b"")], owner="browser")
    doc_id = staged["files"][0]["id"]
    result = first.start("ca_w2_side_gig", document_ids=[doc_id], owner="browser")
    iid = result["state"]["interview_id"]

    restarted = InterviewService(search=no_search, store=InterviewStore(path=database))
    assert restarted.get(iid, owner="browser")["documents"] == [{"id": doc_id, "name": "intake.txt", "count": 1}]
    assert restarted.sync_documents(iid, [doc_id], owner="browser")["output"]["fact"] == "has_side_income"
    assert restarted.sync_documents(iid, [], owner="browser")["output"]["fact"] == "filing_status"
    assert restarted.get(iid, owner="browser")["documents"] == []


def test_store_rejects_a_stale_write(tmp_path):
    database = tmp_path / "interviews.sqlite3"
    store = InterviewStore(path=database)
    svc = InterviewService(search=no_search, store=store)
    result = svc.start("ca_w2_side_gig")
    iid = result["state"]["interview_id"]
    stale = InterviewStore(path=database).get("", iid)
    svc.answer(iid, "single")
    assert store.save("", stale) is False
    assert svc.get(iid)["state"]["facts"] == {"filing_status": "single"}


def test_existing_database_migrates_and_saves_interview_names(tmp_path):
    database = tmp_path / "interviews.sqlite3"
    original = InterviewService(search=no_search, store=InterviewStore(path=database))
    initial = original.start("ca_w2_side_gig", owner="browser")
    iid = initial["state"]["interview_id"]
    connection = sqlite3.connect(database)
    try:
        with connection:
            connection.execute("ALTER TABLE guided_interviews DROP COLUMN title")
    finally:
        connection.close()

    migrated = InterviewService(search=no_search, store=InterviewStore(path=database))
    assert migrated.list("browser")[0]["title"] is None
    assert migrated.get(iid, owner="browser")["output"] == initial["output"]
    migrated.rename(iid, "Follow-up", owner="browser")
    migrated.answer(iid, "single", owner="browser")

    reopened = InterviewService(search=no_search, store=InterviewStore(path=database))
    assert reopened.list("browser")[0]["title"] == "Follow-up"
    assert reopened.get(iid, owner="browser")["output"]["fact"] == "has_side_income"


def test_deleted_interview_stays_deleted_after_restart_and_stale_write(tmp_path):
    database = tmp_path / "interviews.sqlite3"
    store = InterviewStore(path=database)
    owner = "browser"
    svc = InterviewService(search=no_search, store=store)
    result = svc.start("ca_w2_side_gig", owner=owner)
    iid = result["state"]["interview_id"]
    stale = store.get(owner, iid)

    svc.delete(iid, owner=owner)
    restarted_store = InterviewStore(path=database)
    restarted = InterviewService(search=no_search, store=restarted_store)
    assert restarted_store.save(owner, stale) is False
    assert restarted.list(owner) == []
    with pytest.raises(InterviewNotFound):
        restarted.get(iid, owner=owner)


def test_unsure_answer_is_recorded_without_asking_the_model():
    """Web flow: '不确定' is never classified by the tax-question model; it becomes a follow-up."""
    def tax_chat(system, user):
        raise AssertionError("the model must not see an unsure answer")

    svc = InterviewService(search=no_search, tax_chat=tax_chat)
    r = svc.start("ca_w2_side_gig")
    iid = r["state"]["interview_id"]
    r = svc.answer(iid, "不确定", tax_questions=True)
    assert r["output"]["fact"] == "has_side_income"
    assert r["state"]["unsure"] == ["filing_status"]


def test_service_undo_shows_the_question_again():
    """undo(): the last answer is taken back and saved; nothing left to undo -> InterviewClosed."""
    svc = InterviewService(search=no_search)
    iid = svc.start("ca_w2_side_gig")["state"]["interview_id"]
    svc.answer(iid, "single")
    r = svc.undo(iid)
    assert r["output"]["fact"] == "filing_status"
    assert "filing_status" not in svc.get(iid)["state"]["facts"]
    with pytest.raises(InterviewClosed):
        svc.undo(iid)


def test_review_stats_counts_who_read_each_answer():
    """review_stats(): answers counted by reader; tax_qa ignored; client time from start to submit."""
    history = [
        {"question_id": "q1", "answer_text": "single", "parsed_by": "rules"},
        {"question_id": "q2", "answer_text": "about 3000 from tutoring", "parsed_by": "model"},
        {"question_id": "q3", "answer_text": "not sure", "parsed_by": "unsure"},
        {"tax_qa": True, "question": "Is tutoring income taxable?"},
        {"submitted": True, "note": "", "at": "2026-12-01T10:04:00+00:00"},
    ]
    assert review_stats(history, "2026-12-01T10:00:00+00:00") == {
        "answers": 3, "by_rules": 1, "by_model": 1, "unsure": 1, "client_minutes": 4,
    }


def _service_with_staged_upload(owner):
    """A service holding one staged upload (as stage_documents leaves it) attached to a new interview."""
    svc = InterviewService(search=no_search)
    svc._documents["doc-1"] = StagedDocument(owner, "ca_w2_side_gig", "w2-fictional.pdf",
                                             {"filing_status": "single"}, monotonic() + 3600)
    iid = svc.start("ca_w2_side_gig", document_ids=["doc-1"], owner=owner)["state"]["interview_id"]
    return svc, iid


def test_client_delete_removes_the_interview_and_its_staged_uploads(caplog):
    """Only the owner can delete; the staged upload goes too; the audit line names id and actor, no answers."""
    svc, iid = _service_with_staged_upload("browser-a")
    svc.answer(iid, "yes", owner="browser-a")
    with pytest.raises(InterviewNotFound):
        svc.delete(iid, owner="browser-b")
    assert "doc-1" in svc._documents

    with caplog.at_level("INFO", logger="src.app.interviews"):
        svc.delete(iid, owner="browser-a", actor="client:browser-a")
    assert "doc-1" not in svc._documents
    with pytest.raises(InterviewNotFound):
        svc.get(iid, owner="browser-a")
    audit = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Audit:")]
    assert len(audit) == 1 and iid in audit[0] and "client:browser-a" in audit[0]
    assert "single" not in audit[0] and "w2-fictional" not in audit[0]


def test_preparer_delete_removes_any_owners_interview():
    svc, iid = _service_with_staged_upload("browser-a")
    svc.preparer_delete(iid, reviewer="alice")
    assert "doc-1" not in svc._documents
    assert svc._store.find(iid) is None
    with pytest.raises(InterviewNotFound):
        svc.preparer_delete(iid, reviewer="alice")
