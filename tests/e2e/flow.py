"""The end-to-end path through the real pages (tests/e2e/test_smoke.py); Pace slows it for recordings."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

from tests.e2e.serve import INVITE_CODE, PREPARER_NAME, PREPARER_PASSWORD

ROOT = Path(__file__).resolve().parents[2]
SERVE = Path(__file__).with_name("serve.py")

# (click a button or type text, the answer) for the six Form 8843 questions, in order
STUDENT_ANSWERS = [
    ("type", "No, I'm a citizen of Canada"),
    ("click", "No"),
    ("type", "I'm here on an F-1 student visa"),
    ("click", "Yes"),
    ("click", "No"),
    ("click", "No"),
]
STUDENT_DETAILS = {"first_name": "Alex", "last_name": "Example", "citizenship": "Canada",
                   "passport_country": "Canada"}


@dataclass(frozen=True)
class Pace:
    """Recording speed settings; all zero means the normal fast test."""
    hold_ms: int = 0
    type_delay_ms: int = 0
    captions: bool = False


FAST = Pace()

CAPTION_JS = """text => {
  let box = document.getElementById('demo-caption');
  if (!box) {
    box = document.createElement('div');
    box.id = 'demo-caption';
    box.style.cssText = 'position:fixed;top:12px;left:50%;transform:translateX(-50%);z-index:99999;' +
      'background:#0b3d91;color:#fff;font:600 22px system-ui,sans-serif;padding:10px 22px;border-radius:10px;' +
      'box-shadow:0 6px 20px rgba(0,0,0,.25);pointer-events:none';
    document.body.append(box);
  }
  box.textContent = text;
}"""

PANEL_JS = """text => {
  const panel = document.createElement('pre');
  panel.id = 'demo-panel';
  panel.style.cssText = 'position:fixed;right:24px;top:80px;width:560px;max-height:80vh;overflow:auto;z-index:99998;' +
    'background:#111827;color:#e5e7eb;font:15px/1.45 ui-monospace,Consolas,monospace;padding:18px;' +
    'border-radius:12px;box-shadow:0 10px 30px rgba(0,0,0,.35);white-space:pre-wrap';
  panel.textContent = text;
  document.body.append(panel);
}"""


def _hold(page, pace: Pace, factor: float = 1) -> None:
    if pace.hold_ms:
        page.wait_for_timeout(int(pace.hold_ms * factor))


def _caption(page, pace: Pace, text: str) -> None:
    if pace.captions:
        page.evaluate(CAPTION_JS, text)


def _type(page, pace: Pace, selector: str, text: str) -> None:
    if pace.type_delay_ms:
        page.locator(selector).press_sequentially(text, delay=pace.type_delay_ms)
    else:
        page.fill(selector, text)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@contextmanager
def running_server(timeout: float = 60):
    """Start serve.py on a free port with an empty temp database and yield its URL."""
    port = _free_port()
    with tempfile.TemporaryDirectory(prefix="tax-agent-e2e-") as data:
        process = subprocess.Popen([sys.executable, str(SERVE), "--port", str(port), "--data", data],
                                   cwd=ROOT, env=os.environ | {"PYTHONPATH": str(ROOT)})
        base = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + timeout
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"the test server exited with code {process.returncode}")
                try:
                    with urllib.request.urlopen(base + "/healthz", timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                if time.monotonic() > deadline:
                    raise RuntimeError("the test server did not start in time")
                time.sleep(0.2)
            yield base
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()


REPLIES = "#log .bubble.bot, #log .bubble.err"  # a question / summary, or an "answer not understood" error


def _replies(page) -> int:
    return page.locator(REPLIES).count()


def student_flow(page, base: str, one_page: bool = False, pace: Pace = FAST) -> str:
    """Run the student's side and return the interview id."""
    page.goto(base + "/login?next=/interview")
    _caption(page, pace, "Student signs in with an invite code")
    _hold(page, pace)
    _type(page, pace, "input[name=invite_code]", INVITE_CODE)
    page.click("#invite-form button[type=submit]")
    page.wait_for_url("**/interview")

    _caption(page, pace, "Choose the Form 8843 interview")
    _hold(page, pace)
    page.click("#mode-chips button[data-mode=student_8843]")
    _hold(page, pace, 0.5)
    page.click("#start")
    page.locator("#log .quick-answers").first.wait_for()

    for number, (how, text) in enumerate(STUDENT_ANSWERS, 1):
        own_words = " (in her own words: the model reads it, the rules check it)" if how == "type" else ""
        _caption(page, pace, f"Question {number} of {len(STUDENT_ANSWERS)}{own_words}")
        _hold(page, pace)
        before = _replies(page)
        if how == "click":
            page.locator("#log .quick-answers").last.get_by_role("button", name=text, exact=True).click()
        else:
            _type(page, pace, "#answer", text)
        _hold(page, pace, 0.5)
        page.click("#send")
        page.wait_for_function(f"document.querySelectorAll({REPLIES!r}).length > {before}")
        reply = page.locator(REPLIES).last
        assert "err" not in (reply.get_attribute("class") or "").split(), f"{text!r} was refused: {reply.inner_text()}"

    page.get_by_text("Summary for the preparer").wait_for()
    page.get_by_text("Summary for the preparer").scroll_into_view_if_needed()
    _caption(page, pace, "Interview complete: summary for the preparer")
    _hold(page, pace, 2)
    draft_link = page.get_by_role("link", name="Draft Form 8843")
    href = draft_link.get_attribute("href")
    interview_id = href.split("interview=", 1)[1]

    draft = page if one_page else page.context.new_page()
    draft.goto(base + href)
    _caption(draft, pace, "Draft Form 8843: the student adds details (never stored or sent to a model)")
    _hold(draft, pace)
    for name, value in STUDENT_DETAILS.items():
        _type(draft, pace, f"#details [name={name}]", value)
    draft.select_option("#details [name=visa_class]", "F-1")
    _hold(draft, pace, 0.5)
    draft.get_by_role("button", name="Check my form").click()
    draft.locator("#result").wait_for(state="visible")
    draft.locator("#result").scroll_into_view_if_needed()
    if pace.captions:
        draft.mouse.wheel(0, -90)  # keep the table heading clear of the caption
    _caption(draft, pace, "Each line is filled, to confirm, or left for the student")
    _hold(draft, pace, 2.5)
    with draft.expect_download() as download:
        draft.click("#review")
    assert download.value.suggested_filename == "form-8843-review-copy.pdf"
    _caption(draft, pace, "Review copy downloaded (marked: do not mail)")
    _hold(draft, pace)
    if one_page:
        page.goto(base + "/interview")
        _caption(page, pace, "Back to the interview: reopen it from Interview history")
        _hold(page, pace)
        page.click("#open-history")
        _hold(page, pace, 0.5)
        page.locator("#history-list .history-item").first.click()
        page.get_by_text("Summary for the preparer").wait_for()
    else:
        draft.close()
        page.bring_to_front()
    note = page.locator("textarea[aria-label='Note for the preparer']")
    note.scroll_into_view_if_needed()
    _caption(page, pace, "Submit to the preparer with a note")
    _type(page, pace, "textarea[aria-label='Note for the preparer']", "Fictional student, F-1 since 2024.")
    _hold(page, pace, 0.5)
    page.get_by_role("button", name="Submit to preparer").click()
    page.get_by_text("Submitted to the preparer.").wait_for()
    _caption(page, pace, "Submitted: now waiting for the preparer")
    _hold(page, pace, 2)
    return interview_id


def preparer_flow(page, base: str, interview_id: str, pace: Pace = FAST) -> dict:
    """Run the preparer's side and return what we checked (glance card and export)."""
    page.goto(base + "/login?next=/preparer")
    _caption(page, pace, "Preparer signs in")
    _hold(page, pace)
    page.click("#tab-preparer")
    _type(page, pace, "input[name=username]", PREPARER_NAME)
    _type(page, pace, "input[name=password]", PREPARER_PASSWORD)
    page.click("#preparer-form button[type=submit]")
    page.wait_for_url("**/preparer")

    _caption(page, pace, "Recent interviews: open the one waiting for review")
    _hold(page, pace)
    page.locator(f"#recent-rows button[data-id='{interview_id}']").click()
    glance = page.locator("section.glance")
    glance.wait_for()
    assert "Review at a glance" in glance.inner_text()
    rows = dict(zip(glance.locator("dt").all_inner_texts(), glance.locator("dd").all_inner_texts()))
    glance.scroll_into_view_if_needed()
    _caption(page, pace, "Review at a glance: client time, who read each answer, what needs attention")
    _hold(page, pace, 3)
    page.mouse.wheel(0, 500)
    _caption(page, pace, "The full record: facts, flags, documents and every answer")
    _hold(page, pace, 2.5)

    exported = page.request.get(f"{base}/api/v1/preparer/interviews/{interview_id}/export.json").json()
    if pace.captions:
        shown = {key: exported[key] for key in ("schema_version", "interview_id", "status", "submitted_at", "stats")}
        shown["facts"] = [f"{f['fact']} = {f['value'] if isinstance(f['value'], str) else json.dumps(f['value'])}"
                          f" ({f['parsed_by']})" for f in exported["facts"]]
        page.evaluate(PANEL_JS, "GET .../export.json\n\n" + json.dumps(shown, indent=2))
        _caption(page, pace, "Structured export for other tools (export.json)")
        _hold(page, pace, 3.5)
        page.evaluate("document.getElementById('demo-panel')?.remove()")

    approve = page.get_by_role("button", name="Approve")
    approve.scroll_into_view_if_needed()
    _caption(page, pace, "Approve")
    _hold(page, pace)
    approve.click()
    page.get_by_text("Approved.").wait_for()
    _caption(page, pace, "Approved")
    _hold(page, pace, 2)
    status = page.request.get(f"{base}/api/v1/preparer/interviews/{interview_id}").json()["state"]["status"]
    return {"glance": rows, "export": exported, "status": status}
