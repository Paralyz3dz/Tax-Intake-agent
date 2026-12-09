"""
api.py: FastAPI app.

    /interview, /api/v1/interviews/...    guided interview (src/app/interviews.py); / redirects here
    /api/v1/chat                          free-form tax Q&A (src/agent.py)
    /preparer, /api/v1/preparer/...       preparer review of every interview (web and MCP)
    /form-8843, .../forms/8843/...        Form 8843 draft from an interview (src/forms/f8843.py)
    /login, /api/v1/login|logout|session  sign-in when TAX_AGENT_MODE=public (src/app/auth.py)
    /healthz                              liveness and which optional parts are on
    /docs, /openapi.json                  API reference (public mode: signed-in preparers only)

Every JSON endpoint lives on `router`, served at /api/v1/... and, for older pages and scripts,
at the same paths under /api/... (hidden from the API reference).
"""
import asyncio
from contextlib import asynccontextmanager, suppress
from hashlib import sha256
import json
import logging
import re
from secrets import token_urlsafe
from pathlib import Path
from typing import Annotated
from urllib.parse import quote
from uuid import UUID, uuid4

from anyio import to_thread
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from src.agent import create_tax_agent
from src.app import auth
from src.app.documents import MAX_FILE_BYTES, MAX_FILES
from src.app.interviews import (DocumentExtractionUnavailable, InvalidInterviewAnswer, InterviewClosed,
                                InterviewNotFound, InterviewService, KeyedLocks, StagedDocumentUnavailable,
                                list_playbooks)
from src.app.interview_pdf import render_interview_pdf, render_review_pdf
from src.app.limits import current_visitor, get_budget, use_shared_budget
from src.forms import f8843
from src.llm.client import LLMUnavailable, set_call_guard
from src.config import app_settings, llm_settings
from src.db.shared_state import SharedState
from src.workflow.engine import INTAKE


logger = logging.getLogger(__name__)

INTERVIEW_COOKIE = "guided_interview_browser"


def interview_owner(request: Request, response: Response | None = None) -> str:
    token = request.cookies.get(INTERVIEW_COOKIE, "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
        if response is None:
            return ""
        token = token_urlsafe(32)
        response.set_cookie(INTERVIEW_COOKIE, token, max_age=365 * 24 * 60 * 60,
                            httponly=True, samesite="lax", secure=request.url.scheme == "https")
    return sha256(token.encode()).hexdigest()


def _encode_messages(messages: list) -> str:
    """Chat history as JSON: user turns stay plain dicts, agent messages keep their LangChain type."""
    return json.dumps([{"message": message_to_dict(item)} if isinstance(item, BaseMessage) else {"dict": item}
                       for item in messages])


def _decode_messages(raw: str) -> list:
    return [messages_from_dict([item["message"]])[0] if "message" in item else item["dict"]
            for item in json.loads(raw)]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup. If the chat agent fails to build, only /api/chat is off (503); interviews still work.
    Public mode with missing sign-in settings refuses to start."""
    app.state.settings = app_settings()
    auth.check_public_settings(app.state.settings)
    # Sync endpoints run in this thread pool; a request waiting on a model holds one thread.
    to_thread.current_default_thread_limiter().total_tokens = app.state.settings.thread_pool_size
    try:
        app.state.agent = create_tax_agent()
    except Exception as exc:
        logger.warning("Chat agent unavailable (%s); /api/chat will return 503", exc)
        app.state.agent = None
    app.state.interviews = InterviewService.from_env()
    # Chat sessions, model-call counts and sign-in failures live in the interview database, so every
    # worker process sees the same ones. An in-memory database means one process: nothing to share.
    store = app.state.interviews._store
    app.state.shared = SharedState(store)
    if store._memory is None:
        app.state.login_attempts = auth.SharedLoginAttempts(app.state.shared)
        set_call_guard(use_shared_budget(app.state.shared).charge)
    else:
        app.state.login_attempts = auth.LoginAttempts()
        set_call_guard(get_budget().charge)
    app.state.chat_lock = KeyedLocks()
    retention = asyncio.create_task(_retention_loop(app.state.interviews, app.state.settings.retention_days))
    yield
    set_call_guard(None)
    retention.cancel()
    with suppress(asyncio.CancelledError):
        await retention


async def _retention_loop(service: InterviewService, days: int, every: float = 6 * 60 * 60):
    if days <= 0:
        return
    while True:
        try:
            await run_in_threadpool(service.purge_older_than, days)
        except Exception:
            logger.exception("Retention cleanup failed")
        await asyncio.sleep(every)


API_TAGS = [
    {"name": "Client", "description": "The guided interview, as the client (student) sees it."},
    {"name": "Preparer", "description": "Review of every interview. Public mode: signed-in preparers only."},
    {"name": "Forms", "description": "Form 8843 drafts built from a finished interview."},
    {"name": "System", "description": "Sign-in and health."},
]

app = FastAPI(title="Tax Intake Agent API", version="1.0.0", lifespan=lifespan, openapi_tags=API_TAGS)
router = APIRouter()

API_PREFIXES = ("/api/v1", "/api")
STATIC = Path(__file__).parent / "static"
OPEN_PATHS = {"/login", "/healthz", "/workspace.css", "/interview/inter-variable.woff2",
              "/interview/instrument-serif.ttf"} | {
    prefix + endpoint for prefix in API_PREFIXES for endpoint in ("/login", "/logout", "/session")}
DOCS_PATHS = {"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}
# The document upload limit: MAX_FILES files of MAX_FILE_BYTES each, plus room for the multipart framing.
MAX_UPLOAD_BYTES = MAX_FILES * MAX_FILE_BYTES + 64 * 1024


def _api_path(path: str) -> str | None:
    """The path below /api/v1 or /api ("/api/v1/session" -> "/session"); None outside the API."""
    for prefix in API_PREFIXES:
        if path.startswith(prefix + "/"):
            return path[len(prefix):]
    return None


def _needs_preparer(path: str) -> bool:
    return path == "/preparer" or (_api_path(path) or "").startswith("/preparer/")


@app.middleware("http")
async def access_control(request: Request, call_next):
    """Sign-in gate (public mode only; OPEN_PATHS skip it).

    - Not signed in: pages redirect to /login, /api/* get 401.
    - /preparer without the preparer role: 403.
    - /docs, /openapi.json without the preparer role: 404, so the API reference is not advertised.
    - Sets request.state.session (None in local mode) and the visitor that model calls are counted against.
    """
    settings = request.app.state.settings
    path = request.url.path
    request.state.session = None
    if settings.public and path in DOCS_PATHS:
        session = auth.session_from(settings, request.cookies.get(auth.SESSION_COOKIE))
        if session is None or not session.is_preparer:
            return JSONResponse({"detail": "Not Found"}, status_code=404)
    elif settings.public and path not in OPEN_PATHS:
        session = auth.session_from(settings, request.cookies.get(auth.SESSION_COOKIE))
        if session is None or (_needs_preparer(path) and not session.is_preparer):
            if path.startswith("/api/"):
                if session is None:
                    return JSONResponse({"detail": "Sign in to continue."}, status_code=401)
                return JSONResponse({"detail": "Preparer sign-in required."}, status_code=403)
            return RedirectResponse("/login?next=" + quote(path), status_code=303)
        request.state.session = session
    token = current_visitor.set(_visitor(request))
    try:
        return await call_next(request)
    finally:
        current_visitor.reset(token)


def _visitor(request: Request) -> str:
    return interview_owner(request) or "ip:" + (request.client.host if request.client else "unknown")


class LoginRequest(BaseModel):
    """Either invite_code (client) or username + password (preparer)."""
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"invite_code": "demo-1"}, {"username": "alice", "password": "example-password"}]})

    invite_code: str = Field(default="", max_length=200)
    username: str = Field(default="", max_length=100)
    password: str = Field(default="", max_length=200)


LOCAL_SESSION = {"mode": "local", "role": "preparer", "name": "local"}


@app.get("/login", response_class=FileResponse, include_in_schema=False)
def login_page():
    return FileResponse(STATIC / "login.html", headers={"Cache-Control": "no-store"})


@router.post("/login", tags=["System"], summary="Sign in")
def login(payload: LoginRequest, request: Request, response: Response):
    """Local mode always succeeds. Public: 401 wrong credentials, 429 after too many failures per IP."""
    settings = request.app.state.settings
    if not settings.public:
        return LOCAL_SESSION
    ip = request.client.host if request.client else "unknown"
    attempts = request.app.state.login_attempts
    if attempts.blocked(ip):
        raise HTTPException(429, "Too many failed sign-ins. Try again in 15 minutes.")
    if payload.username:
        session = auth.check_password(settings, payload.username, payload.password)
    else:
        session = auth.check_invite(settings, payload.invite_code)
    if session is None:
        attempts.fail(ip)
        raise HTTPException(401, "That sign-in did not work.")
    response.set_cookie(auth.SESSION_COOKIE, auth.sign(settings, session), max_age=auth.SESSION_SECONDS,
                        httponly=True, samesite="lax", secure=request.url.scheme == "https")
    return {"mode": "public", "role": session.role, "name": session.name}


@router.post("/logout", status_code=204, tags=["System"], summary="Sign out")
def logout():
    response = Response(status_code=204)
    response.delete_cookie(auth.SESSION_COOKIE)
    return response


@router.get("/session", tags=["System"], summary="Current session")
def current_session(request: Request):
    settings = request.app.state.settings
    if not settings.public:
        return LOCAL_SESSION
    session = auth.session_from(settings, request.cookies.get(auth.SESSION_COOKIE))
    return {"mode": "public", "role": session.role if session else None, "name": session.name if session else None}


@app.get("/healthz", tags=["System"], summary="Health check")
def healthz(request: Request):
    service = request.app.state.interviews
    return {"status": "ok", "mode": "public" if request.app.state.settings.public else "local",
            "llm": service.normalizer is not None, "llm_provider": llm_settings().provider,
            "chat": request.app.state.agent is not None,
            "guide_passages": len(service.evidence) if service.evidence is not None else 0}


class ChatRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"message": "Is income from tutoring taxable for an F-1 student?"}]})

    message: str = Field(min_length=1, max_length=10000)
    session_id: UUID | None = None

    @field_validator("message")
    @classmethod
    def strip_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Message must not be blank.")
        return value


class ChatResponse(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"session_id": "6f1c2a52-3b8e-4d7a-9f10-2c4b5e6d7a8b",
         "answer": "Generally yes: tutoring pay is income. See IRS Publication 519."}]})

    session_id: UUID
    answer: str


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse("/interview", status_code=307)


DAILY_LIMIT = "The daily limit for questions has been reached. Please try again tomorrow."


@router.post("/chat", response_model=ChatResponse, tags=["Client"], summary="Ask a free-form tax question")
def chat(payload: ChatRequest, request: Request):
    """503 no agent, 404 unknown session, 502 agent failed, 429 daily budget spent (checked before
    and during the answer). A failed turn leaves the saved history unchanged."""
    state = request.app.state
    if state.agent is None:
        raise HTTPException(503, "Chat is not configured. Set LLM_API_KEY and restart.")
    if not get_budget().allows(current_visitor.get()):
        raise HTTPException(429, DAILY_LIMIT)
    session_id = payload.session_id or uuid4()
    # One turn at a time per session inside this worker; across workers the version number catches a
    # turn saved meanwhile, and this turn is then answered again on the newer history (once).
    with state.chat_lock(str(session_id)):
        for _ in range(2):
            answer, saved = _chat_turn(state, payload, session_id)
            if saved:
                return ChatResponse(session_id=session_id, answer=answer)
    raise HTTPException(409, "This conversation changed. Send your message again.")


def _chat_turn(state, payload: ChatRequest, session_id: UUID) -> tuple[str, bool]:
    """Answer one message on the saved history; (answer, whether it was saved)."""
    version = None
    messages = []
    if payload.session_id is not None:
        found = state.shared.load_chat(str(session_id))
        if found is None:
            raise HTTPException(404, "Session expired. Start a new conversation.")
        messages, version = _decode_messages(found[0]), found[1]
    messages.append({"role": "user", "content": payload.message})
    try:
        result = state.agent.invoke(
            {"messages": messages}, config={"recursion_limit": 20}
        )
        final = result["messages"][-1]
        if final.type != "ai" or getattr(final, "tool_calls", []):
            raise ValueError("Agent did not produce a final answer.")
        content = final.content
        answer = content if isinstance(content, str) else "\n".join(
            block.get("text", "") for block in content if isinstance(block, dict)
        )
        if not answer.strip():
            raise ValueError("Agent returned an empty answer.")
    except LLMUnavailable:
        raise HTTPException(429, DAILY_LIMIT) from None
    except Exception:
        logger.exception("Chat agent invocation failed")
        raise HTTPException(502, "Unable to get an answer. Please try again.") from None
    return answer, state.shared.save_chat(str(session_id), _encode_messages(result["messages"]), version)


class StartRequest(BaseModel):
    """priority: section ids to ask first. background: free-text note from the client."""
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"scenario": "ca_w2_side_gig", "background": "Graduate student, part-time tutoring on weekends."}]})

    scenario: str = Field(min_length=1, max_length=100)
    priority: list[str] = Field(default_factory=list, max_length=20)
    background: str = Field(default="", max_length=2000)
    document_ids: list[UUID] = Field(default_factory=list, max_length=MAX_FILES)


class AnswerRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"answer": "single", "question_id": "q_filing_status"},
        {"answer": "about 3000 from tutoring", "question_id": "q_side_income"}]})

    answer: str | None = Field(default=None, min_length=1, max_length=2000)
    question_id: str | None = Field(default=None, max_length=100)
    document_ids: list[UUID] = Field(default_factory=list, max_length=MAX_FILES)

    @field_validator("answer")
    @classmethod
    def strip_answer(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Answer must not be blank.")
        return value

    @model_validator(mode="after")
    def require_content(self):
        if self.answer is None and not self.document_ids:
            raise ValueError("Send an answer or attach a file.")
        return self


class RenameInterviewRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"title": "2026 return - tutoring income"}]})

    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100,
                                           pattern=r"^[^\x00-\x1f\x7f]+$")]


class SubmitInterviewRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"note": "Please check the income amount."}]})

    note: str = Field(default="", max_length=2000)


class DecisionRequest(SubmitInterviewRequest):
    model_config = ConfigDict(json_schema_extra={"examples": [
        {"approve": True, "note": ""}, {"approve": False, "note": "Upload the 1099-NEC, then resubmit."}]})

    approve: bool


class SyncDocumentsRequest(BaseModel):
    document_ids: list[UUID] = Field(max_length=MAX_FILES)


def _json_example(example: dict) -> dict:
    return {200: {"content": {"application/json": {"example": example}}}}


SNAPSHOT_EXAMPLE = {
    "interview_id": "594ba41a-ba28-4594-9dea-baba638ee0e5", "scenario": "ca_w2_side_gig",
    "status": "in_progress", "facts": {"filing_status": "single"}, "flags": [], "missing_docs": [],
    "unsure": [], "answered": 1, "priority": [], "triggers": [], "last_parsed_by": "rules",
}
QUESTION_EXAMPLE = {
    "type": "question", "question_id": "q_side_income", "fact": "side_income", "input_type": "money",
    "options": [], "question": "About how much did you earn from that side work in total?",
    "why_ask": "Net self-employment earnings of $400 or more owe self-employment tax.", "references": [], "citations": [],
}
TURN_EXAMPLE = _json_example({"output": QUESTION_EXAMPLE, "state": SNAPSHOT_EXAMPLE})
PREPARER_LIST_EXAMPLE = _json_example({"interviews": [{
    "interview_id": "594ba41a-ba28-4594-9dea-baba638ee0e5", "channel": "web",
    "status": "waiting_for_preparer", "title": "2026 return - tutoring income",
    "created_at": "2026-12-01T10:00:00.000000+00:00", "updated_at": "2026-12-01T10:04:00.000000+00:00",
    "answered": 8, "escalations": 1, "priority": [], "background": "",
}]})


@app.get("/interview", response_class=FileResponse, include_in_schema=False)
def interview_page(request: Request):
    response = FileResponse(Path(__file__).parent / "static" / "interview.html",
                            headers={"Cache-Control": "no-store"})
    interview_owner(request, response)
    return response


@app.get("/interview/inter-variable.woff2", response_class=FileResponse, include_in_schema=False)
def interview_font():
    font = Path(__file__).parent / "static" / "fonts" / "InterVariable.woff2"
    return FileResponse(font, media_type="font/woff2")


@app.get("/workspace.css", response_class=FileResponse, include_in_schema=False)
def workspace_stylesheet():
    return FileResponse(Path(__file__).parent / "static" / "workspace.css", media_type="text/css",
                        headers={"Cache-Control": "no-store"})


@app.get("/interview/instrument-serif.ttf", response_class=FileResponse, include_in_schema=False)
def interview_title_font():
    font = Path(__file__).parent / "static" / "fonts" / "InstrumentSerif-Regular.ttf"
    return FileResponse(font, media_type="font/ttf")


@router.get("/playbooks", tags=["Client"], summary="List interview playbooks")
def playbooks():
    return {"playbooks": list_playbooks()}


@router.get("/interviews", tags=["Client"], summary="List my interviews")
def interview_list(request: Request):
    owner = interview_owner(request)
    interviews = request.app.state.interviews.list(owner) if owner else []
    return JSONResponse({"interviews": interviews}, headers={"Cache-Control": "no-store"})


@router.post("/interviews", tags=["Client"], summary="Start an interview", responses=TURN_EXAMPLE)
def start(payload: StartRequest, request: Request, response: Response):
    """404 unknown scenario, 422 bad priority, 409 a staged document is gone."""
    try:
        owner = interview_owner(request, response)
        result = request.app.state.interviews.start(
            payload.scenario, payload.priority, payload.background,
            [str(document_id) for document_id in payload.document_ids], owner=owner,
        )
        response.headers["Cache-Control"] = "no-store"
        return result
    except StagedDocumentUnavailable as exc:
        raise HTTPException(409, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(404 if "scenario" in str(exc) else 422, str(exc)) from None


@router.post("/interviews/{interview_id}/answer", tags=["Client"], summary="Answer the current question",
             responses=TURN_EXAMPLE)
def answer(interview_id: str, payload: AnswerRequest, request: Request):
    try:
        result = request.app.state.interviews.answer(
            interview_id, payload.answer, payload.question_id, owner=interview_owner(request),
            document_ids=[str(document_id) for document_id in payload.document_ids],
            tax_questions=True,
        )
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except InterviewNotFound:
        raise HTTPException(404, "Interview not found. Start a new one.") from None
    except (InterviewClosed, StagedDocumentUnavailable) as exc:
        raise HTTPException(409, str(exc)) from None
    except InvalidInterviewAnswer as exc:
        raise HTTPException(422, str(exc)) from None


@router.post("/interviews/{interview_id}/undo", tags=["Client"], summary="Undo the last answer")
def undo_answer(interview_id: str, request: Request):
    """409 when there is nothing to undo or the preparer has already decided."""
    try:
        result = request.app.state.interviews.undo(interview_id, owner=interview_owner(request))
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except InterviewNotFound:
        raise HTTPException(404, "Interview not found. Start a new one.") from None
    except InterviewClosed as exc:
        raise HTTPException(409, str(exc)) from None


@router.post("/interview-documents", tags=["Client"], summary="Upload documents for the model to read")
async def stage_documents(request: Request, response: Response, scenario: str = INTAKE):
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "multipart/form-data":
        raise HTTPException(415, "Send the files as multipart form data.")
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "This upload is too large. Choose smaller files.")

    async def limited_stream():
        remaining = MAX_UPLOAD_BYTES
        async for chunk in request.stream():
            remaining -= len(chunk)
            if remaining < 0:
                raise HTTPException(413, "This upload is too large. Choose smaller files.")
            yield chunk

    try:
        form = await MultiPartParser(request.headers, limited_stream(), max_files=MAX_FILES,
                                     max_fields=0).parse()
    except MultiPartException:
        raise HTTPException(400, f"Attach up to {MAX_FILES} files in the files field.") from None
    try:
        files = form.getlist("files")
        if not files or len(files) != len(form.multi_items()) or not all(
            isinstance(file, UploadFile) and file.filename for file in files
        ):
            raise HTTPException(422, "Attach one or more files in the files field.")
        uploads = []
        for file in files:
            filename = Path(file.filename.replace("\\", "/")).name
            uploads.append((filename, await file.read(MAX_FILE_BYTES + 1)))
    finally:
        await form.close()

    try:
        owner = interview_owner(request, response)
        result = await run_in_threadpool(request.app.state.interviews.stage_documents, scenario, uploads, owner=owner)
        response.headers["Cache-Control"] = "no-store"
        return result
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from None
    except DocumentExtractionUnavailable as exc:
        raise HTTPException(503, str(exc)) from None


@router.delete("/interview-documents/{document_id}", status_code=204,
               tags=["Client"], summary="Remove an uploaded document")
def remove_document(document_id: UUID, request: Request):
    request.app.state.interviews.remove_document(str(document_id), owner=interview_owner(request))
    return Response(status_code=204)


@router.put("/interviews/{interview_id}/documents",
            tags=["Client"], summary="Set the documents attached to an interview")
def sync_documents(interview_id: str, payload: SyncDocumentsRequest, request: Request):
    try:
        result = request.app.state.interviews.sync_documents(
            interview_id, [str(document_id) for document_id in payload.document_ids], owner=interview_owner(request),
        )
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except InterviewNotFound:
        raise HTTPException(404, "Interview not found.") from None
    except (InterviewClosed, StagedDocumentUnavailable) as exc:
        raise HTTPException(409, str(exc)) from None


@router.get("/interviews/{interview_id}", tags=["Client"], summary="Get one of my interviews")
def get_interview(interview_id: str, request: Request):
    try:
        result = request.app.state.interviews.get(interview_id, owner=interview_owner(request))
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except InterviewNotFound:
        raise HTTPException(404, "Interview not found.") from None


@router.patch("/interviews/{interview_id}", tags=["Client"], summary="Rename one of my interviews")
def rename_interview(interview_id: str, payload: RenameInterviewRequest, request: Request):
    try:
        result = request.app.state.interviews.rename(interview_id, payload.title, owner=interview_owner(request))
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except InterviewNotFound:
        raise HTTPException(404, "Interview not found.") from None


@router.delete("/interviews/{interview_id}", status_code=204, tags=["Client"], summary="Delete one of my interviews")
def delete_interview(interview_id: str, request: Request):
    try:
        owner = interview_owner(request)
        # The audit log names the browser by a short prefix of its opaque id, never by the invite code.
        request.app.state.interviews.delete(interview_id, owner=owner, actor="client:" + owner[:12])
    except InterviewNotFound:
        raise HTTPException(404, "Interview not found.") from None
    return Response(status_code=204)


@router.post("/interviews/{interview_id}/submit", tags=["Client"], summary="Submit an interview for preparer review")
def submit_interview(interview_id: str, request: Request, payload: SubmitInterviewRequest | None = None):
    try:
        result = request.app.state.interviews.submit_for_review(
            interview_id, payload.note.strip() if payload else "", owner=interview_owner(request),
        )
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except InterviewNotFound:
        raise HTTPException(404, "Interview not found.") from None
    except InterviewClosed as exc:
        raise HTTPException(409, str(exc)) from None


PREPARER_STATUSES = {"in_progress", "waiting_for_preparer", "approved", "returned"}


@app.get("/preparer", response_class=FileResponse, include_in_schema=False)
def preparer_page():
    return FileResponse(Path(__file__).parent / "static" / "preparer.html", headers={"Cache-Control": "no-store"})


@router.get("/preparer/interviews", tags=["Preparer"], summary="List all interviews",
            responses=PREPARER_LIST_EXAMPLE)
def preparer_list(request: Request, status: str | None = None, limit: int = 100):
    """All owners' interviews (web and MCP), newest first. Unlike /api/interviews, not filtered by browser."""
    if status is not None and status not in PREPARER_STATUSES:
        raise HTTPException(422, f"status must be one of {sorted(PREPARER_STATUSES)}")
    items = request.app.state.interviews.preparer_list(status, max(1, min(limit, 500)))
    return JSONResponse({"interviews": items}, headers={"Cache-Control": "no-store"})


@router.get("/preparer/interviews/{interview_id}", tags=["Preparer"], summary="Get an interview for review")
def preparer_get(interview_id: str, request: Request):
    try:
        result = request.app.state.interviews.preparer_get(interview_id)
    except InterviewNotFound:
        raise HTTPException(404, "Interview not found.") from None
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


@router.delete("/preparer/interviews/{interview_id}", status_code=204, tags=["Preparer"],
               summary="Delete any interview")
def preparer_delete(interview_id: str, request: Request):
    """Deletes the interview and its staged uploads, and writes an audit log line. 404 if there is none."""
    session = request.state.session
    try:
        request.app.state.interviews.preparer_delete(interview_id, reviewer=session.name if session else "")
    except InterviewNotFound:
        raise HTTPException(404, "Interview not found.") from None
    return Response(status_code=204)


EXPORT_EXAMPLE = _json_example({
    "schema_version": "1.0", "interview_id": "594ba41a-ba28-4594-9dea-baba638ee0e5",
    "scenario": "ca_w2_side_gig", "status": "waiting_for_preparer", "channel": "web",
    "created_at": "2026-12-01T10:00:00.000000+00:00", "submitted_at": "2026-12-01T10:04:00+00:00",
    "facts": [{"fact": "filing_status", "label": "Were you married at the end of last year, ...?",
               "value": "single", "question_id": "q_filing_status", "parsed_by": "rules"}],
    "flags": [], "missing_docs": ["Form 1099-NEC"],
    "needs_follow_up": [], "references": {"retrieved": [], "to_verify": ["IRS Pub 17"], "not_in_kb": []},
    "decisions": [],
    "stats": {"answers": 8, "by_rules": 6, "by_model": 1, "unsure": 1, "client_minutes": 4},
})


@router.get("/preparer/interviews/{interview_id}/export.json", tags=["Preparer"],
            summary="Export an interview as structured JSON", responses=EXPORT_EXAMPLE)
def preparer_export(interview_id: str, request: Request):
    """Format: docs/export.schema.json. No uploaded file contents or Form 8843 details (never stored)."""
    try:
        result = request.app.state.interviews.preparer_export(interview_id)
    except InterviewNotFound:
        raise HTTPException(404, "Interview not found.") from None
    short_id = re.sub(r"[^a-zA-Z0-9]", "", interview_id)[:8]
    return JSONResponse(result, headers={
        "Cache-Control": "no-store", "Content-Disposition": f'attachment; filename="interview-{short_id}.json"'})


@router.post("/preparer/interviews/{interview_id}/decision",
             tags=["Preparer"], summary="Approve or return an interview")
def preparer_decide(interview_id: str, payload: DecisionRequest, request: Request):
    """409 unless the interview is waiting for the preparer."""
    try:
        session = request.state.session
        result = request.app.state.interviews.preparer_decide(interview_id, payload.approve, payload.note,
                                                              reviewer=session.name if session else "")
    except InterviewNotFound:
        raise HTTPException(404, "Interview not found.") from None
    except InterviewClosed as exc:
        raise HTTPException(409, str(exc)) from None
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


@router.get("/interviews/{interview_id}/summary.pdf", tags=["Client"], summary="Download my interview summary (PDF)")
def interview_summary_pdf(interview_id: str, request: Request):
    try:
        interview = request.app.state.interviews.summary_export(interview_id, owner=interview_owner(request))
    except InterviewNotFound:
        raise HTTPException(404, "Interview not found.") from None
    except InterviewClosed as exc:
        raise HTTPException(409, str(exc)) from None
    state = interview["state"]
    interview_id = state["interview_id"]
    pdf = render_interview_pdf(
        state["facts"], interview_id=interview_id, title=interview["title"], created_at=interview["created_at"],
    )
    return pdf_download_response(pdf, "interview-summary", interview_id)


@router.get("/preparer/interviews/{interview_id}/summary.pdf",
            tags=["Preparer"], summary="Download the review record (PDF)")
def preparer_summary_pdf(interview_id: str, request: Request):
    try:
        review = request.app.state.interviews.preparer_get(interview_id)
    except InterviewNotFound:
        raise HTTPException(404, "Interview not found.") from None
    return pdf_download_response(render_review_pdf(review), "interview-review", review["state"]["interview_id"])


def pdf_download_response(pdf: bytes, name: str, interview_id: str) -> Response:
    short_id = re.sub(r"[^a-zA-Z0-9]", "", interview_id)[:8]
    return Response(pdf, media_type="application/pdf", headers={
        "Cache-Control": "no-store",
        "Content-Disposition": f'attachment; filename="{name}-{short_id}.pdf"',
    })


class Form8843Request(BaseModel):
    """details: what the student typed on the form page (validated by f8843.clean_details, 422 if bad).
    Privacy: used for this one request only. Never stored, logged or sent to a model.
    confirmed: ids of the checklist items the student ticked."""
    details: dict = Field(default_factory=dict)
    confirmed: list[Annotated[str, StringConstraints(max_length=40)]] = Field(default_factory=list, max_length=50)

    @field_validator("details")
    @classmethod
    def limit_details(cls, value: dict) -> dict:
        if len(value) > 30:
            raise ValueError("Too many detail fields.")
        return value


@app.get("/form-8843", response_class=FileResponse, include_in_schema=False)
def form_8843_page(request: Request):
    """Opened from a finished interview as /form-8843?interview=<id>."""
    response = FileResponse(STATIC / "form8843.html", headers={"Cache-Control": "no-store"})
    interview_owner(request, response)
    return response


def _form_8843_plan(interview_id: str, payload: Form8843Request, request: Request) -> dict:
    try:
        interview = request.app.state.interviews.get(interview_id, owner=interview_owner(request))
    except InterviewNotFound:
        raise HTTPException(404, "Interview not found.") from None
    try:
        details = f8843.clean_details(payload.details)
    except f8843.FormDetailsError as exc:
        raise HTTPException(422, str(exc)) from None
    state = interview["state"]
    return f8843.build_plan(state["facts"], details, state["unsure"])


@router.post("/interviews/{interview_id}/forms/8843/plan", tags=["Forms"], summary="Plan the Form 8843 fields")
def form_8843_plan(interview_id: str, payload: Form8843Request, request: Request):
    """Each field's value and status: filled / confirm / user_only / missing."""
    return JSONResponse(_form_8843_plan(interview_id, payload, request), headers={"Cache-Control": "no-store"})


@router.post("/interviews/{interview_id}/forms/8843/review.pdf",
             tags=["Forms"], summary="Download the Form 8843 review copy (PDF)")
def form_8843_review_pdf(interview_id: str, payload: Form8843Request, request: Request):
    """Marked-up copy plus checklist page, stamped "do not mail"."""
    plan = _form_8843_plan(interview_id, payload, request)
    return pdf_download_response(f8843.render_pdf(plan, "review"), "form-8843-review", interview_id)


@router.post("/interviews/{interview_id}/forms/8843/final.pdf",
             tags=["Forms"], summary="Download the final Form 8843 (PDF)")
def form_8843_final_pdf(interview_id: str, payload: Form8843Request, request: Request):
    """Pages 1-2 to print, sign and mail. 409 with the open items until every check is confirmed."""
    plan = _form_8843_plan(interview_id, payload, request)
    try:
        pdf = f8843.render_pdf(plan, "final", confirmed=payload.confirmed)
    except f8843.FormNotReady as exc:
        return JSONResponse({"detail": "The final form is not ready yet.", "reasons": exc.reasons},
                            status_code=409, headers={"Cache-Control": "no-store"})
    return pdf_download_response(pdf, "form-8843", interview_id)


app.include_router(router, prefix="/api/v1")
app.include_router(router, prefix="/api", include_in_schema=False)
