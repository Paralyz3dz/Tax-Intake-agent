"""
adversarial_report.py: run tests/test_adversarial.py and print one row per category.

    python scripts/adversarial_report.py

Every parametrized case is one hostile input. Categories come from the test function names
(test_a_... is A). Two control tests that are not attacks are left out of the count. The last line
says how many inputs were tried and how many invalid values got saved: a failed case in A, B or C
means an invalid value reached the interview state. Exit code 1 if any case failed.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = {
    "a": "A  Prompt injection (fooled model obeys)",
    "b": "B  Invalid values from the model",
    "c": "C  Contradictory, empty or oversized answers",
    "d": "D  References retrieval never returned",
    "e": "E  Final Form 8843 before confirmation",
    "f": "F  Wrong sign-in or someone else's interview",
    "g": "G  Hostile ids",
}
SAVES_VALUES = {"a", "b", "c"}  # a failure here means an unvalidated value was saved
CONTROLS = {"test_a_legal_value_from_an_injection_stays_traceable", "test_d_with_retrieval_down_nothing_is_marked_verified"}


def run_tests(xml_path: Path) -> int:
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_adversarial.py",
               f"--junitxml={xml_path}"]
    return subprocess.run(command, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode


def tally(xml_path: Path) -> tuple[Counter, Counter, list[str]]:
    cases, passed, failed = Counter(), Counter(), []
    for case in ET.parse(xml_path).getroot().iter("testcase"):
        name = case.get("name", "")
        function = name.split("[", 1)[0]
        match = re.match(r"test_([a-g])_", function)
        if not match or function in CONTROLS:
            continue
        category = match.group(1)
        cases[category] += 1
        if case.find("failure") is None and case.find("error") is None and case.find("skipped") is None:
            passed[category] += 1
        else:
            failed.append(name)
    return cases, passed, failed


def main() -> int:
    with tempfile.TemporaryDirectory() as folder:
        xml_path = Path(folder) / "adversarial.xml"
        code = run_tests(xml_path)
        if not xml_path.exists():
            print("The adversarial tests did not run (pytest exit code %d)." % code)
            return 1
        cases, passed, failed = tally(xml_path)

    width = max(len(label) for label in CATEGORIES.values())
    print(f"{'Category'.ljust(width)}  Cases  Passed")
    print(f"{'-' * width}  -----  ------")
    for key, label in CATEGORIES.items():
        print(f"{label.ljust(width)}  {cases[key]:>5}  {passed[key]:>6}")
    total, total_passed = sum(cases.values()), sum(passed.values())
    print(f"{'-' * width}  -----  ------")
    print(f"{'Total'.ljust(width)}  {total:>5}  {total_passed:>6}")
    for name in failed:
        print("FAILED:", name)
    saved = sum(1 for name in failed if re.match(r"test_([abc])_", name))
    print(f"\n{total} adversarial inputs, {saved} unvalidated values saved")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
