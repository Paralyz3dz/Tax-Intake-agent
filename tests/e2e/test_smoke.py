"""End-to-end smoke test in a real (headless) Chromium, student to approval."""
import os

import pytest

pytestmark = pytest.mark.e2e

if os.environ.get("RUN_E2E") != "1":
    pytest.skip("end-to-end tests run only with RUN_E2E=1", allow_module_level=True)

sync_api = pytest.importorskip("playwright.sync_api")

from tests.e2e.flow import STUDENT_ANSWERS, preparer_flow, running_server, student_flow  # noqa: E402


@pytest.fixture(scope="module")
def server():
    with running_server() as base:
        yield base


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        yield browser
        browser.close()


def test_student_to_approval(server, browser):
    student = browser.new_context(accept_downloads=True)
    interview_id = student_flow(student.new_page(), server)
    student.close()

    preparer = browser.new_context()
    checked = preparer_flow(preparer.new_page(), server, interview_id)
    preparer.close()

    glance = checked["glance"]
    typed = sum(1 for how, _ in STUDENT_ANSWERS if how == "type")
    assert glance["Answers"] == str(len(STUDENT_ANSWERS))
    assert glance["Read by model"] == str(typed)
    assert glance["Read by rules"] == str(len(STUDENT_ANSWERS) - typed)
    assert glance["Client time"] != "not submitted yet"

    exported = checked["export"]
    assert exported["schema_version"] == "1.0"
    assert exported["interview_id"] == interview_id
    assert {fact["fact"]: fact["value"] for fact in exported["facts"]}["student_visa_type"] == "f_visa"
    assert checked["status"] == "approved"
