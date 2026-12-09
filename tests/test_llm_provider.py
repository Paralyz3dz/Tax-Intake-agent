"""Swappable model provider (docs/llm-providers.md): settings reach the SDK, and a slow or failing
provider falls back to rules only instead of breaking the interview. The SDK is faked: no network."""
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src import config
from src.app.api import app
from src.app.interviews import InterviewService
from src.llm import client as client_module
from src.llm.client import chat_json
from src.llm.normalize import make_normalizer


@pytest.fixture
def fake_sdk(monkeypatch):
    """Records how the OpenAI client was built and what it sent; `fail` makes every call raise."""
    record = {"clients": [], "requests": [], "fail": None}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            record["clients"].append(kwargs)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **kwargs):
            record["requests"].append(kwargs)
            if record["fail"] is not None:
                raise record["fail"]
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"value": "single"}'))])

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: None)
    for name in ("LLM_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL", "OPENAI_BASE_URL", "LLM_MODEL", "OPENAI_MODEL",
                 "LLM_EXTRACT_MODEL", "OPENAI_EXTRACT_MODEL", "LLM_TIMEOUT_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(client_module, "_call_guard", None)
    return record


def test_local_base_url_model_and_timeout_reach_the_sdk_without_a_key(fake_sdk, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LLM_EXTRACT_MODEL", "qwen2.5:7b-instruct")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "12")
    assert chat_json("system", "user") == {"value": "single"}
    built = fake_sdk["clients"][-1]
    assert built["base_url"] == "http://localhost:11434/v1"
    assert built["api_key"] == "not-needed"  # the SDK refuses an empty key; local servers ignore it
    assert built["timeout"] == 12.0 and built["max_retries"] == 0
    assert fake_sdk["requests"][-1]["model"] == "qwen2.5:7b-instruct"


def test_an_explicit_timeout_still_wins(fake_sdk, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "12")
    chat_json("system", "user", timeout=3)
    assert fake_sdk["clients"][-1]["timeout"] == 3 and fake_sdk["clients"][-1]["base_url"] is None


def test_timeout_falls_back_to_rules_like_a_spent_budget(fake_sdk, monkeypatch):
    """The model times out: free text gets 'enter the value directly', exact answers still work."""
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    fake_sdk["fail"] = TimeoutError("Request timed out.")
    svc = InterviewService(search=lambda q: {"matches": []}, normalizer=make_normalizer(chat=chat_json))
    iid = svc.start("ca_w2_side_gig")["state"]["interview_id"]
    out = svc.answer(iid, "she is not married")["output"]
    assert out["type"] == "error" and "enter the value directly" in out["message"]
    assert svc.answer(iid, "single")["output"]["type"] == "question"


def test_timeout_never_becomes_a_500(fake_sdk, monkeypatch):
    """Through HTTP the same timeout is an ordinary 200 answer asking for the exact value."""
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    fake_sdk["fail"] = TimeoutError("Request timed out.")
    service = classmethod(lambda cls: cls(search=lambda q: {"matches": []}, normalizer=make_normalizer(chat=chat_json)))
    with patch("src.app.api.create_tax_agent", return_value=MagicMock()), \
         patch.object(InterviewService, "from_env", service), TestClient(app) as http:
        iid = http.post("/api/v1/interviews", json={"scenario": "ca_w2_side_gig"}).json()["state"]["interview_id"]
        response = http.post(f"/api/v1/interviews/{iid}/answer", json={"answer": "she is not married"})
        assert response.status_code == 200
        assert "enter the value directly" in response.json()["output"]["message"]


def test_healthz_names_the_provider_but_not_its_address(fake_sdk, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://10.0.0.5:8000/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-secret-value")
    with patch("src.app.api.create_tax_agent", return_value=MagicMock()), \
         patch.object(InterviewService, "from_env", classmethod(lambda cls: cls(search=lambda q: {"matches": []}))), \
         TestClient(app) as http:
        response = http.get("/healthz")
    assert response.json()["llm_provider"] == "custom"
    assert "10.0.0.5" not in response.text and "sk-secret" not in response.text
