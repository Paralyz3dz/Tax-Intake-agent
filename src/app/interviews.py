"""
interviews.py: the interview service behind the web API.

Framework-free on purpose: api.py only translates HTTP <-> these methods, so this logic is tested
without FastAPI and could sit behind another UI. Interviews are stored by owner so they can be resumed.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import re
from threading import BoundedSemaphore, Lock
from time import time
from uuid import uuid4

from src.config import app_settings
from src.app.documents import TAX_YEAR, extract_document_facts
from src.db.interview_store import Interview, InterviewStore
from src.llm.client import LLMUnavailable
from src.llm.interview_qa import MAX_SEARCHES, respond_to_question
from src.llm.normalize import unreadable_message
from src.workflow.engine import (INTAKE, MODULES, PLAYBOOKS, apply_triggers, load_scenario, record_answer, review, undo, sections,
                                 start_interview, step, summarize)
from src.workflow.guide_evidence import load as load_guide_evidence
from src.workflow.state import State

logger = logging.getLogger(__name__)

MCP_OWNER = "mcp-assistant"


class InterviewNotFound(KeyError):
    """No accessible interview with this id."""


class InterviewClosed(RuntimeError):
    """The interview is not in a status that allows this action."""


class InvalidInterviewAnswer(ValueError):
    pass


class DocumentExtractionUnavailable(RuntimeError):
    pass


class StagedDocumentUnavailable(RuntimeError):
    pass


@dataclass
class StagedDocument:
    """Answers read from one uploaded file, waiting to be attached. expires_at: Unix time."""
    owner: str
    scenario: str
    name: str
    facts: dict
    expires_at: float


STAGED_SECONDS = 24 * 60 * 60


class StagedDocuments:
    """Staged uploads by document id: in memory (directory None), or one JSON file per document in a
    directory (e.g. /data/staged) that every worker process shares. Holds extracted answers, never the
    uploaded file itself. Expired entries are dropped by purge()."""

    _ID = re.compile(r"^[A-Za-z0-9-]{1,64}$")

    def __init__(self, directory: Path | None = None):
        self._directory = Path(directory) if directory else None
        self._memory: dict[str, StagedDocument] = {}
        if self._directory:
            self._directory.mkdir(parents=True, exist_ok=True)

    def _path(self, document_id: str) -> Path | None:
        return self._directory / f"{document_id}.json" if self._ID.match(document_id) else None

    def get(self, document_id: str) -> StagedDocument | None:
        if self._directory is None:
            return self._memory.get(document_id)
        path = self._path(document_id)
        try:
            return StagedDocument(**json.loads(path.read_text(encoding="utf-8"))) if path else None
        except (OSError, ValueError, TypeError):
            return None

    def __contains__(self, document_id: str) -> bool:
        return self.get(document_id) is not None

    def __setitem__(self, document_id: str, document: StagedDocument) -> None:
        if self._directory is None:
            self._memory[document_id] = document
            return
        path = self._path(document_id)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(asdict(document)), encoding="utf-8")
        os.replace(temporary, path)  # readers never see a half-written file

    def pop(self, document_id: str, default=None):
        document = self.get(document_id)
        if self._directory is None:
            self._memory.pop(document_id, None)
        elif document is not None:
            self._path(document_id).unlink(missing_ok=True)
        return document if document is not None else default

    def purge(self, now: float) -> None:
        if self._directory is None:
            self._memory = {key: doc for key, doc in self._memory.items() if doc.expires_at > now}
            return
        for path in self._directory.glob("*.json"):
            document = self.get(path.stem)
            if document is None or document.expires_at <= now:
                path.unlink(missing_ok=True)


def list_playbooks() -> list[dict]:
    """The modular intake first (with its sections), then every single-scenario playbook."""
    items = []
    if MODULES.exists():
        definition, _ = load_scenario(INTAKE)
        items.append({"id": INTAKE, "title": definition["title"], "status": "draft",
                      "sections": sections(definition)})
    for folder in sorted(PLAYBOOKS.iterdir()):
        path = folder / "scenario.json"
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            items.append({"id": d["id"], "title": d["title"], "status": d.get("status", ""), "sections": []})
    return items


def snapshot(state: State) -> dict:
    """What the page's sidebar shows."""
    history = [entry for entry in state.history if "tax_qa" not in entry and "submitted" not in entry]
    return {
        "interview_id": state.interview_id,
        "scenario": state.scenario,
        "status": state.status,
        "facts": {k: v for k, v in state.facts.items() if v is not None},
        "flags": state.flags,
        "missing_docs": state.missing_docs,
        "unsure": list(state.unsure),
        "answered": sum("attachments" not in entry or "answer_text" in entry for entry in history),
        "priority": list(state.priority),
        "triggers": sorted({b["keyword"] for b in state.boosted}),
        "last_parsed_by": history[-1].get("parsed_by") if history else None,
    }


def review_stats(history: list[dict], created_at: str) -> dict:
    """At-a-glance numbers for the preparer: who read each answer, and how long the client took."""
    answers = [entry for entry in history if "answer_text" in entry]
    by = {"rules": 0, "model": 0, "unsure": 0}
    for entry in answers:
        if entry.get("parsed_by") in by:
            by[entry["parsed_by"]] += 1
    submitted = next((entry for entry in reversed(history) if entry.get("submitted")), None)
    client_minutes = None
    if submitted and submitted.get("at"):
        elapsed = datetime.fromisoformat(submitted["at"]) - datetime.fromisoformat(created_at)
        client_minutes = max(1, round(elapsed.total_seconds() / 60))
    return {"answers": len(answers), "by_rules": by["rules"], "by_model": by["model"],
            "unsure": by["unsure"], "client_minutes": client_minutes}


EXPORT_SCHEMA_VERSION = "1.0"


def build_export(state: State, record: dict) -> dict:
    """The interview as structured JSON for other tools (docs/export.schema.json).

    Only what the interview record holds: no uploaded file contents and no Form 8843 details (never stored).
    """
    definition, questions = load_scenario(state.scenario)
    by_fact = {q["fact"]: q for q in questions}
    rules = {rule["id"]: rule for rule in definition["escalation_rules"]}
    parsed_by = {}
    for entry in state.history:
        for fact in entry.get("facts", {}):
            parsed_by[fact] = entry.get("parsed_by")
    facts = []
    for fact, value in state.facts.items():
        if value is None:
            continue
        question = by_fact.get(fact, {})
        facts.append({"fact": fact, "label": question.get("question", fact), "value": value,
                      "question_id": question.get("id"), "parsed_by": parsed_by.get(fact)})
    flags = []
    for flag in state.flags:
        rule = rules.get(flag["rule"], {})
        flags.append({"reason": flag["reason"], "rule": flag["rule"]}
                     | {key: rule[key] for key in ("module", "source") if rule.get(key)})
    summary = summarize(state)
    submitted = next((entry for entry in reversed(state.history) if entry.get("submitted")), {})
    return {
        "schema_version": EXPORT_SCHEMA_VERSION,
        "interview_id": state.interview_id,
        "scenario": state.scenario,
        "status": state.status,
        "channel": "mcp" if record["owner"] == MCP_OWNER else "web",
        "created_at": record["created_at"],
        "submitted_at": submitted.get("at"),
        "facts": facts,
        "flags": flags,
        "missing_docs": list(state.missing_docs),
        "needs_follow_up": [{"fact": fact, "label": by_fact[fact]["question"] if fact in by_fact else fact}
                            for fact in state.unsure],
        "references": {"retrieved": summary["citations_retrieved"], "to_verify": summary["references_to_verify"],
                       "not_in_kb": summary["references_not_in_kb"]},
        "decisions": [{key: entry[key] for key in ("decision", "note", "by", "at") if key in entry}
                      for entry in state.history if "decision" in entry],
        "stats": review_stats(state.history, record["created_at"]),
    }


def _audit_deletion(interview_id: str, actor: str) -> None:
    """One audit line per deleted interview: id, who, when. Never answers or personal details."""
    logger.info("Audit: interview %s deleted by %s at %s", interview_id, actor,
                datetime.now(timezone.utc).isoformat(timespec="seconds"))


def _no_search(query: str) -> dict:
    return {"matches": []}


class KeyedLocks:
    """One lock per key (an interview id, a chat session id). Different keys never wait on each other.
    An entry lives only while some caller uses it, so the dictionary does not grow."""

    def __init__(self):
        self._guard = Lock()
        self._locks: dict[str, list] = {}  # key -> [Lock, callers using it]

    def __len__(self) -> int:
        return len(self._locks)

    @contextmanager
    def __call__(self, key: str):
        with self._guard:
            entry = self._locks.setdefault(key, [Lock(), 0])
            entry[1] += 1
        try:
            with entry[0]:
                yield
        finally:
            with self._guard:
                entry[1] -= 1
                if entry[1] == 0 and self._locks.get(key) is entry:
                    del self._locks[key]


class _Unchanged:
    """Returned by an _update() change that found nothing to write."""

    def __init__(self, result):
        self.result = result


class InterviewService:
    """Owns all running interviews and calls the engine for each turn.

    search      retrieval function (None = real retrieval via engine._default_search)
    normalizer  model note reader from src/llm/normalize.py (None = rules only)
    evidence    prebuilt guide passages (src/workflow/guide_evidence.py), served before any
                live retrieval; None = always retrieve live
    model_slots, model_queue_timeout
                at most model_slots model calls at once; a call that waits longer than
                model_queue_timeout seconds for a slot falls back to rules only

    Concurrency (docs/perf.md): each interview has its own lock, held only to read or write it, never
    during a model call. A write checks the store's version number, so a change made meanwhile by
    another request (or another worker process) is detected and the change is redone once.
    """

    def __init__(self, search=None, normalizer=None, document_chat=None, store=None, *, tax_chat=None,
                 evidence=None, model_slots: int = 8, model_queue_timeout: float = 10.0,
                 staging_dir: Path | None = None):
        self.search = search
        self.evidence = evidence
        self.normalizer = normalizer
        self.document_chat = document_chat
        self.tax_chat = tax_chat
        self._store = store if store is not None else InterviewStore()
        self._lock = Lock()  # guards self._documents only, for the moment it is read or changed
        self._cache: dict[tuple, dict] = {}
        self._documents = StagedDocuments(staging_dir)
        self._interview_lock = KeyedLocks()
        self._model_slots = BoundedSemaphore(model_slots)
        self.model_queue_timeout = model_queue_timeout

    def _update(self, interview_id: str, owner: str, change):
        """Read the interview, apply change(interview) outside any lock, write it back.

        change mutates its private copy (model calls happen there) and returns the result, or
        _Unchanged(result) when there is nothing to write. If another request saved the interview in
        between, the change is redone once on the newer copy; a second conflict is InterviewClosed.
        """
        for _ in range(2):
            with self._interview_lock(interview_id):
                interview = self._get(interview_id, owner)
            result = change(interview)
            if isinstance(result, _Unchanged):
                return result.result
            with self._interview_lock(interview_id):
                if self._store.save(owner, interview):
                    return result
        raise InterviewClosed("The interview changed. Reopen it from history and try again.")

    def _take_model_slot(self) -> bool:
        return self._model_slots.acquire(timeout=self.model_queue_timeout)

    def _limited_normalizer(self):
        """self.normalizer behind the model slots; a full queue reads like any other model failure."""
        if self.normalizer is None:
            return None
        normalizer = self.normalizer

        def limited(fact: dict, question: dict, note: str) -> str:
            if not self._take_model_slot():
                raise ValueError(unreadable_message(fact["name"], "too many requests at once"))
            try:
                return normalizer(fact, question, note)
            finally:
                self._model_slots.release()
        return limited

    def _limited_chat(self, chat):
        """A chat function behind the model slots: a full queue raises LLMUnavailable, which callers handle."""
        if chat is None:
            return None

        def limited(*args, **kwargs):
            if not self._take_model_slot():
                raise LLMUnavailable("too many requests at once")
            try:
                return chat(*args, **kwargs)
            finally:
                self._model_slots.release()
        return limited

    @classmethod
    def from_env(cls) -> "InterviewService":
        """Build from src/config.py settings. Every model call goes through chat_json(), whose call guard
        counts it against the daily budget (src/app/limits.py).
        """
        settings = app_settings()
        search = None if settings.retrieval_enabled else _no_search
        normalizer = None
        document_chat = None
        if settings.fake_llm_delay and settings.public:
            logger.warning("TAX_AGENT_FAKE_LLM_DELAY is ignored in public mode")
        elif settings.fake_llm_delay:
            from src.llm.normalize import make_fake_normalizer
            normalizer = make_fake_normalizer(settings.fake_llm_delay)
            logger.warning("Load-test mode: fake note reader sleeping %.1fs, no model calls", settings.fake_llm_delay)
        elif settings.llm_enabled:
            from src.llm.client import chat_json
            from src.llm.normalize import make_normalizer
            normalizer = make_normalizer()
            if normalizer is not None:
                document_chat = chat_json
        logger.info("Interview service: retrieval=%s, llm=%s",
                    "off" if search else "on", "on" if normalizer else "off")
        store = InterviewStore(path=settings.interview_db_path, postgres_url=settings.interview_database_url)
        evidence = load_guide_evidence(settings.guide_evidence)
        logger.info("Guide passages: %s", f"{len(evidence)} prebuilt" if evidence else "live retrieval only")
        return cls(search=search, normalizer=normalizer, document_chat=document_chat, store=store,
                   tax_chat=document_chat, evidence=evidence, model_slots=settings.llm_max_concurrency,
                   model_queue_timeout=settings.llm_queue_timeout, staging_dir=settings.staging_dir)

    def _cached_search(self, query: str, *, question: dict | None = None) -> dict:
        """Retrieve once per query: a question shown again after an unreadable answer reuses the result.
        Failed searches raise and are not cached, so they are retried.
        """
        context = question if self.search is None and question is not None else {}
        key = (query, context.get("id"), context.get("question"), context.get("why_ask"))
        if key in self._cache:
            return self._cache[key]
        if self.search is not None:
            result = self.search(query)
        else:
            from src.workflow.engine import _default_search
            result = _default_search(query, question=question)
        if not result.get("rerank_fallback"):
            self._cache[key] = result
        return result

    def _search_question(self, question: dict) -> dict:
        if self.evidence is not None:
            prebuilt = self.evidence.lookup(question)
            if prebuilt is not None:
                return prebuilt
        return self._cached_search(question["retrieval_query"], question=question)

    def _step(self, state: State, owner: str, answer_text: str | None = None) -> tuple[State, dict]:
        return step(state, answer_text, question_search=self._search_question,
                    normalizer=self._limited_normalizer(), auto_submit=owner == MCP_OWNER)

    def _get(self, interview_id: str, owner: str) -> Interview:
        interview = self._store.get(owner, interview_id)
        if interview is None:
            raise InterviewNotFound(interview_id)
        return interview

    def list(self, owner: str = "") -> list[dict]:
        return self._store.list(owner)

    def purge_older_than(self, days: int) -> int:
        if days <= 0:
            return 0
        removed = self._store.delete_not_updated_since(datetime.now(timezone.utc) - timedelta(days=days))
        if removed:
            logger.info("Retention: deleted %d interview(s) not updated for %d days", removed, days)
        return removed

    def rename(self, interview_id: str, title: str, *, owner: str = "") -> dict:
        with self._interview_lock(interview_id):
            if not self._store.rename(owner, interview_id, title):
                raise InterviewNotFound(interview_id)
        return {"title": title}

    def delete(self, interview_id: str, *, owner: str = "", actor: str = "") -> None:
        """Delete one of owner's interviews and its staged uploads. InterviewNotFound if it is not theirs."""
        with self._interview_lock(interview_id):
            interview = self._store.get(owner, interview_id)
            if interview is None or not self._store.delete(owner, interview_id):
                raise InterviewNotFound(interview_id)
        self._forget_documents(interview)
        _audit_deletion(interview_id, actor or "client")

    def preparer_delete(self, interview_id: str, *, reviewer: str = "") -> None:
        """delete() for an interview of any owner."""
        with self._interview_lock(interview_id):
            found = self._store.find(interview_id)
            interview = self._store.get(found["owner"], interview_id) if found else None
            if interview is None or not self._store.delete_by_id(interview_id):
                raise InterviewNotFound(interview_id)
        self._forget_documents(interview)
        _audit_deletion(interview_id, "preparer:" + (reviewer or "local"))

    def _forget_documents(self, interview: Interview) -> None:
        """Drop the staged uploads attached to a deleted interview."""
        with self._lock:
            for document_id in interview.documents:
                self._documents.pop(document_id, None)

    def start(self, scenario: str, priority: list[str] | None = None, background: str = "",
              document_ids: list[str] | None = None, *, owner: str = "") -> dict:
        """ValueError for an unknown scenario or priority section.
        Returns {"output": first question guide, "state": snapshot}.
        """
        if scenario not in {p["id"] for p in list_playbooks()}:
            raise ValueError(f"Unknown scenario {scenario!r}")
        state = start_interview(scenario, priority, background)
        documents = self._selected_documents(state, document_ids or [], owner, {})
        _, conflicts = self._update_document_facts(state, documents)
        state, out = self._step(state, owner)
        self._store.create(owner, Interview(state, out, documents, conflicts))
        return {"output": out, "state": snapshot(state), "conflicts": conflicts}

    def answer(self, interview_id: str, answer_text: str | None, question_id: str | None = None,
               *, owner: str = "", document_ids: list[str] | None = None, tax_questions: bool = False) -> dict:
        """One engine step. Returns {"output": question | error | summary, "state": snapshot}."""
        tax_qa = None
        if tax_questions and answer_text is not None:
            guide = self._get(interview_id, owner).output
            if guide["type"] == "question" and (question_id is None or question_id == guide["question_id"]):
                from src.workflow.engine import _default_search

                question_id = guide["question_id"]
                tax_qa = respond_to_question(
                    self._limited_chat(self.tax_chat), self.search or _default_search, guide, answer_text, TAX_YEAR,
                    max_searches=1 if self.search is _no_search else MAX_SEARCHES,
                )

        def change(interview: Interview):
            state = interview.state
            attachments_only = bool(document_ids) and answer_text is None
            if state.status != "in_progress" and not (attachments_only and state.status == "waiting_for_preparer"):
                raise InterviewClosed(f"Interview is {state.status}")
            if not attachments_only and interview.output["type"] != "question":
                raise InterviewClosed("The interview has no remaining questions.")
            if question_id is not None and (not state.asked or state.asked[-1] != question_id):
                raise InterviewClosed("The current question changed. Refresh the interview before answering.")

            if tax_qa is not None:
                turn = {"question": guide["question"], "message": answer_text, "tax_qa": tax_qa}
                if document_ids:
                    result = self._answer_with_documents(interview, None, document_ids, owner, tax_turn=turn)
                else:
                    state.history.append(turn)
                    result = {"output": interview.output, "state": snapshot(state)}
                unchanged = isinstance(result, _Unchanged)
                result = result.result if unchanged else result
                result["output"] = {"type": "tax_qa", "tax_qa": tax_qa, "guide": result["output"]}
                return _Unchanged(result) if unchanged else result
            if document_ids:
                return self._answer_with_documents(interview, answer_text, document_ids, owner)
            interview.state, out = self._step(state, owner, answer_text)
            interview.output = out.get("guide", out)
            return {"output": out, "state": snapshot(interview.state)}

        return self._update(interview_id, owner, change)

    def undo(self, interview_id: str, *, owner: str = "") -> dict:
        """InterviewClosed after the preparer's decision, and also when there is nothing to undo."""
        def change(interview: Interview):
            try:
                interview.state, out = undo(interview.state, question_search=self._search_question)
            except (RuntimeError, ValueError) as exc:
                raise InterviewClosed(str(exc)) from None
            interview.output = out
            return {"output": out, "state": snapshot(interview.state)}

        return self._update(interview_id, owner, change)

    def _answer_with_documents(self, interview: Interview, answer_text: str | None,
                               document_ids: list[str], owner: str, *, tax_turn: dict | None = None) -> dict:
        state = interview.state
        selected = self._selected_documents(state, document_ids, owner, interview.documents)
        uploaded = [{"id": key, "name": doc["name"]} for key, doc in selected.items()
                    if key not in interview.documents]
        if answer_text is None and not uploaded and tax_turn is None:
            return _Unchanged({"output": interview.output, "state": snapshot(state), "conflicts": interview.conflicts})

        if tax_turn is not None:
            if uploaded:
                tax_turn["attachments"] = uploaded
            state.history.append(tax_turn)
        elif answer_text is not None:
            error = record_answer(state, answer_text, self._limited_normalizer())
            if error is not None:
                raise InvalidInterviewAnswer(error)
            if uploaded:
                state.history[-1]["attachments"] = uploaded
        else:
            state.history.append({"attachments": uploaded})

        interview.documents = interview.documents | selected
        changed, interview.conflicts = self._update_document_facts(state, interview.documents)
        if changed:
            state.status = "in_progress"
        if state.status == "in_progress":
            interview.state, interview.output = self._step(state, owner)
        else:
            interview.output = summarize(state)
        return {"output": interview.output, "state": snapshot(state), "conflicts": interview.conflicts}

    def stage_documents(self, scenario: str, files: list[tuple[str, bytes]], *, owner: str = "") -> dict:
        if scenario not in {p["id"] for p in list_playbooks()}:
            raise ValueError(f"Unknown scenario {scenario!r}")
        if self.document_chat is None:
            raise DocumentExtractionUnavailable("Document extraction requires an enabled model and OPENAI_API_KEY.")
        definition, questions = load_scenario(scenario)
        extracted = extract_document_facts(files, definition, questions, self._limited_chat(self.document_chat))
        reports = []
        with self._lock:
            now = time()
            self._documents.purge(now)
            for item in extracted:
                name, facts = item["name"], item["facts"]
                report = {"id": None, "name": name, "count": len(facts)}
                if item.get("error"):
                    report["error"] = item["error"]
                if facts:
                    document_id = str(uuid4())
                    self._documents[document_id] = StagedDocument(owner, scenario, name, facts, now + STAGED_SECONDS)
                    report["id"] = document_id
                reports.append(report)
        return {"tax_year": TAX_YEAR, "files": reports}

    def remove_document(self, document_id: str, *, owner: str = "") -> None:
        with self._lock:
            document = self._documents.get(document_id)
            if document is not None and document.owner == owner:
                self._documents.pop(document_id)

    def _selected_documents(self, state: State, document_ids: list[str], owner: str, saved: dict) -> dict:
        documents = {}
        now = time()
        for document_id in dict.fromkeys(document_ids):
            if document_id in saved:
                documents[document_id] = saved[document_id]
                continue
            with self._lock:
                document = self._documents.get(document_id)
            if (document is None or document.owner != owner or document.expires_at <= now
                    or document.scenario != state.scenario):
                raise StagedDocumentUnavailable("A staged file is unavailable. Remove it or upload it again.")
            documents[document_id] = {"name": document.name, "facts": document.facts}
        return documents

    def _update_document_facts(self, state: State, documents: dict) -> tuple[bool, list[str]]:
        candidates, sources, conflicts = {}, {}, set()
        for document in documents.values():
            for key, value in document["facts"].items():
                if candidates.setdefault(key, value) != value:
                    conflicts.add(key)
                sources.setdefault(key, []).append(document["name"])

        previous = {}
        manual_history = []
        for entry in state.history:
            if entry.get("parsed_by") == "document":
                previous.update(entry["facts"])
            else:
                manual_history.append(entry)
        for key in previous:
            state.facts[key] = None

        accepted = {}
        for key, value in candidates.items():
            manual_value = state.facts.get(key)
            if manual_value is not None and manual_value != value:
                conflicts.add(key)
            if manual_value is None and key not in conflicts:
                accepted[key] = value
        state.facts.update(accepted)

        if previous or accepted:
            _, questions = load_scenario(state.scenario)
            question_ids = {q["fact"]: q["id"] for q in questions}
            state.history = manual_history + [
                {"question_id": question_ids[key], "facts": {key: value}, "parsed_by": "document",
                 "files": list(dict.fromkeys(sources[key]))}
                for key, value in accepted.items()
            ]
        changed = previous != accepted
        if changed:
            state.flags.clear()
            state.missing_docs.clear()
            review(state)
        return changed, sorted(conflicts)

    def sync_documents(self, interview_id: str, document_ids: list[str], *, owner: str = "") -> dict:
        def change(interview: Interview):
            state = interview.state
            if state.status not in {"in_progress", "waiting_for_preparer"}:
                raise InterviewClosed(f"Interview is {state.status}")
            documents = self._selected_documents(state, document_ids, owner, interview.documents)
            changed, conflicts = self._update_document_facts(state, documents)
            if changed:
                state.status = "in_progress"
            if state.status == "in_progress":
                interview.state, interview.output = self._step(state, owner)
            else:
                interview.output = summarize(state)
            interview.documents = documents
            interview.conflicts = conflicts
            return {"output": interview.output, "state": snapshot(interview.state), "conflicts": conflicts}

        return self._update(interview_id, owner, change)

    def get(self, interview_id: str, *, owner: str = "") -> dict:
        interview = self._get(interview_id, owner)
        state = interview.state
        _, questions = load_scenario(state.scenario)
        prompts = {question["id"]: question["question"] for question in questions}
        turns = []
        for entry in state.history:
            turn = {}
            if "tax_qa" in entry:
                turn.update(question=entry["question"], answer=entry["message"], tax_qa=entry["tax_qa"])
            elif "answer_text" in entry:
                turn.update(question=prompts.get(entry["question_id"], "Previous question"), answer=entry["answer_text"])
            if "attachments" in entry:
                turn["attachments"] = [item for item in entry["attachments"] if item["id"] in interview.documents]
                if not turn["attachments"]:
                    del turn["attachments"]
            if turn:
                turns.append(turn)
        return {
            "state": snapshot(state),
            "history": state.history,
            "turns": turns,
            "output": interview.output,
            "documents": [
                {"id": key, "name": document["name"], "count": len(document["facts"])}
                for key, document in interview.documents.items()
            ],
            "conflicts": interview.conflicts,
        }

    def submit_for_review(self, interview_id: str, note: str = "", *, owner: str = "") -> dict:
        def change(interview: Interview):
            state = interview.state
            if state.status == "waiting_for_preparer":
                return _Unchanged({"state": snapshot(state)})
            if state.status != "in_progress":
                raise InterviewClosed(f"Interview is {state.status}")
            if interview.output.get("type") != "summary":
                raise InterviewClosed("Finish the interview before submitting it for review.")
            state.status = "waiting_for_preparer"
            state.history.append({"submitted": True, "note": note,
                                  "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            interview.output = interview.output | {"status": state.status}
            return {"state": snapshot(state)}

        return self._update(interview_id, owner, change)

    def decide(self, interview_id: str, approve: bool, note: str = "", *, owner: str = "",
               reviewer: str = "") -> dict:
        """Only while waiting_for_preparer (else InterviewClosed). Appends {"decision", "note", "at"} to history,
        plus "by" when a preparer is signed in.
        """
        def change(interview: Interview):
            state = interview.state
            if state.status != "waiting_for_preparer":
                raise InterviewClosed(f"Interview is {state.status}, not waiting for the preparer")
            state.status = "approved" if approve else "returned"
            state.history.append({"decision": state.status, "note": note} | ({"by": reviewer} if reviewer else {})
                                 | {"at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            interview.output = interview.output | {"status": state.status}
            return {"state": snapshot(state)}

        return self._update(interview_id, owner, change)

    def add_note(self, interview_id: str, note: str, *, owner: str = "") -> list[str]:
        """Record something else the client said; its trigger words move matching questions forward."""
        def change(interview: Interview):
            state = interview.state
            if state.status != "in_progress":
                raise InterviewClosed(f"Interview is {state.status}")
            definition, _ = load_scenario(state.scenario)
            triggers = apply_triggers(state, definition, note)
            state.history.append({"note": note, "triggers": triggers})
            return triggers

        return self._update(interview_id, owner, change)

    def preparer_list(self, status: str | None = None, limit: int = 100) -> list[dict]:
        """All owners' interviews (web and MCP), newest first."""
        rows = self._store.list_all(status, limit)
        items = []
        for row in rows:
            state = row["state"]
            history = state.get("history", [])
            items.append({
                "interview_id": row["interview_id"],
                "channel": "mcp" if row["owner"] == MCP_OWNER else "web",
                "status": row["status"], "title": row["title"],
                "created_at": row["created_at"], "updated_at": row["updated_at"],
                "answered": sum(1 for entry in history if entry.get("question_id")),
                "escalations": len(state.get("flags", [])),
                "priority": state.get("priority", []),
                "background": next((entry["background"] for entry in history if entry.get("background")), ""),
            })
        return items

    def preparer_get(self, interview_id: str) -> dict:
        """One interview of any owner, with question labels, and the summary once finished."""
        found = self._store.find(interview_id)
        if found is None:
            raise InterviewNotFound(interview_id)
        result = self.get(interview_id, owner=found["owner"])
        _, questions = load_scenario(result["state"]["scenario"])
        output = result["output"]
        return result | {
            "channel": "mcp" if found["owner"] == MCP_OWNER else "web",
            "created_at": found["created_at"], "updated_at": found["updated_at"], "title": found["title"],
            "summary": output if output.get("type") == "summary" else None,
            "labels": {q["fact"]: q["question"] for q in questions},
            "question_prompts": {q["id"]: q["question"] for q in questions},
            "stats": review_stats(result["history"], found["created_at"]),
        }

    def preparer_export(self, interview_id: str) -> dict:
        """build_export() for an interview of any owner."""
        found = self._store.find(interview_id)
        if found is None:
            raise InterviewNotFound(interview_id)
        interview = self._get(interview_id, found["owner"])
        return build_export(interview.state, found)

    def summary_export(self, interview_id: str, *, owner: str) -> dict:
        record = self._store.find(interview_id)
        if record is None or record["owner"] != owner:
            raise InterviewNotFound(interview_id)
        interview = self._get(interview_id, owner)
        if interview.output.get("type") != "summary":
            raise InterviewClosed("Finish the interview before downloading its summary.")
        return {"state": snapshot(interview.state), "title": record["title"], "created_at": record["created_at"]}

    def preparer_decide(self, interview_id: str, approve: bool, note: str = "", *, reviewer: str = "") -> dict:
        """decide() for an interview of any owner."""
        found = self._store.find(interview_id)
        if found is None:
            raise InterviewNotFound(interview_id)
        return self.decide(interview_id, approve, note, owner=found["owner"], reviewer=reviewer)
