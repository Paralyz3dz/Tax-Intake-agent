"""
compare_models.py: replay tests/cases under two model configurations and compare them.

    python scripts/compare_models.py --a configs/openai.env --b configs/ollama.env
    python scripts/compare_models.py --a configs/openai.env --b configs/ollama.env --json results.json
    python scripts/compare_models.py --dry-run          # no model: checks the script itself runs

Each config file holds the LLM_* settings of one provider (docs/llm-providers.md), for example:

    LLM_BASE_URL=http://localhost:11434/v1
    LLM_API_KEY=
    LLM_EXTRACT_MODEL=qwen2.5:7b-instruct
    LLM_TIMEOUT_SECONDS=60

Only the config file is used: .env and the shell environment are ignored for LLM_* settings.

What it measures. The case files answer in exact values ("yes", "35235", "single") that the rules read
without a model. To make the model do the work, every answer a case gives is rephrased the way a
client might say it ("Yes, I did.", "roughly $35,235", "single, I think"), with fixed wording so both
configurations see the same text. Questions the case does not answer get the typical exact answer
(as in tests/test_cases.py) and never reach the model.

Per configuration it reports:
    accuracy        rephrased answers the model read to the case's exact value (fallbacks count as wrong)
    cases correct   cases whose escalation flags equal the expected set
    model calls     calls made (the note reader; tax questions and documents are not exercised)
    latency         mean and p95 seconds per model call
    fallbacks       answers the model could not read; the exact value is then entered so the case goes on
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import dotenv_values  # noqa: E402

import src.llm.client as client  # noqa: E402
from src.config import LLMSettings  # noqa: E402
from src.llm.normalize import make_normalizer  # noqa: E402
from src.workflow.engine import fact_definition, load_scenario, parse_value, start_interview, step  # noqa: E402

CASES = ROOT / "tests" / "cases"
TYPICAL = {"ca_resident_full_year": "yes", "is_us_citizen": "yes"}


def no_search(query: str) -> dict:
    return {"matches": []}


def default_answer(question: dict) -> str:
    """Same typical answers as tests/test_cases.py."""
    if question["fact"] in TYPICAL:
        return TYPICAL[question["fact"]]
    if question["input_type"] == "bool":
        return "no"
    if question["input_type"] == "enum":
        return question["options"][0]
    return "0"


def rephrase(kind: str, exact: str) -> str:
    """The exact answer as a client might say it, so the rules fail and the model must read it."""
    if kind == "bool":
        return "Yes, I did." if exact.strip().lower() in {"yes", "true", "y"} else "No, not last year."
    if kind == "money":
        return f"roughly ${int(float(exact)):,}"
    if kind == "enum":
        return exact.replace("_", " ") + ", I think"
    return exact


def load_settings(path: Path) -> LLMSettings:
    values = {key: (value or "").strip() for key, value in dotenv_values(path).items()}
    model = values.get("LLM_MODEL") or "gpt-4o-mini"
    return LLMSettings(
        api_key=values.get("LLM_API_KEY", ""),
        base_url=values.get("LLM_BASE_URL") or None,
        model=model,
        extract_model=values.get("LLM_EXTRACT_MODEL") or model,
        temperature=0.0,
        timeout_seconds=float(values.get("LLM_TIMEOUT_SECONDS") or 30),
    )


class Meter:
    """Wraps a chat function: counts calls and times each one."""

    def __init__(self, chat):
        self.chat = chat
        self.latencies: list[float] = []

    def __call__(self, system: str, user: str) -> dict:
        started = time.perf_counter()
        try:
            return self.chat(system, user)
        finally:
            self.latencies.append(time.perf_counter() - started)


def run_case(case: dict, normalizer, definition: dict) -> dict:
    """One case start to summary; rephrased answers go through the normalizer."""
    state = start_interview("intake", case.get("priority", []), case.get("background", ""))
    state, out = step(state, search=no_search)
    expected, fell_back = {}, set()
    for _ in range(300):
        if out["type"] == "summary":
            break
        question = out.get("guide", out) if out["type"] == "error" else out
        fact = question["fact"]
        if fact not in case["answers"]:
            state, out = step(state, default_answer(question), search=no_search)
            continue
        kind = fact_definition(definition, fact)["type"]
        exact = case["answers"][fact]
        expected[fact] = parse_value(fact_definition(definition, fact), exact)
        state, out = step(state, rephrase(kind, exact), search=no_search, normalizer=normalizer)
        if out["type"] == "error":
            fell_back.add(fact)
            state, out = step(state, exact, search=no_search)
    else:
        raise RuntimeError(f"{case['name']}: interview did not finish in 300 turns")
    # A fallback counts as wrong even though the exact value was then entered to finish the case.
    correct = sum(fact not in fell_back and state.facts.get(fact) == value for fact, value in expected.items())
    flags_ok = sorted(f["rule"] for f in out["flags"]) == sorted(case["expect"]["flags"])
    return {"answers": len(expected), "correct": correct, "fallbacks": len(fell_back), "flags_ok": flags_ok}


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]


def run_config(name: str, chat, cases: list[dict]) -> dict:
    definition, _ = load_scenario("intake")
    meter = Meter(chat)
    normalizer = make_normalizer(chat=meter)
    results = [run_case(case, normalizer, definition) for case in cases]
    answers = sum(r["answers"] for r in results)
    return {
        "config": name,
        "cases": len(results),
        "cases_correct": sum(r["flags_ok"] for r in results),
        "answers": answers,
        "accuracy": sum(r["correct"] for r in results) / answers if answers else 0.0,
        "fallbacks": sum(r["fallbacks"] for r in results),
        "model_calls": len(meter.latencies),
        "mean_latency_s": statistics.fmean(meter.latencies) if meter.latencies else 0.0,
        "p95_latency_s": p95(meter.latencies),
    }


def chat_for(settings: LLMSettings):
    """chat_json() pinned to one configuration (no call guard: offline script)."""
    def chat(system: str, user: str) -> dict:
        original = client.llm_settings
        client.llm_settings = lambda: settings
        try:
            return client.chat_json(system, user)
        finally:
            client.llm_settings = original
    return chat


def dry_run_chat(cases_by_answer: dict):
    """A stand-in model that reads every rephrased answer correctly, instantly. Tests the script, not a model."""
    def chat(system: str, user: str) -> dict:
        request = json.loads(user)
        return {"value": cases_by_answer.get((request["fact"], request["assistant_note"])), "reason": "dry run"}
    return chat


def print_table(rows: list[dict]) -> None:
    header = ["config", "cases correct", "accuracy", "fallbacks", "model calls", "mean s", "p95 s"]
    lines = [header] + [[
        r["config"], f"{r['cases_correct']}/{r['cases']}", f"{r['accuracy']:.1%} of {r['answers']}",
        str(r["fallbacks"]), str(r["model_calls"]), f"{r['mean_latency_s']:.2f}", f"{r['p95_latency_s']:.2f}",
    ] for r in rows]
    widths = [max(len(line[i]) for line in lines) for i in range(len(header))]
    for i, line in enumerate(lines):
        print("  ".join(cell.ljust(width) for cell, width in zip(line, widths)))
        if i == 0:
            print("  ".join("-" * width for width in widths))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--a", type=Path, help="first config file (LLM_* settings)")
    parser.add_argument("--b", type=Path, help="second config file")
    parser.add_argument("--cases", type=Path, default=CASES, help="folder of case JSON files")
    parser.add_argument("--json", type=Path, help="also write the results to this file")
    parser.add_argument("--dry-run", action="store_true", help="use a stand-in model; no network")
    args = parser.parse_args(argv)

    cases = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(args.cases.glob("*.json"))]
    definition, _ = load_scenario("intake")
    if args.dry_run:
        lookup = {(fact, rephrase(fact_definition(definition, fact)["type"], exact)): exact
                  for case in cases for fact, exact in case["answers"].items()}
        configs = [("dry-run", dry_run_chat(lookup))]
    else:
        if not args.a or not args.b:
            parser.error("give --a and --b config files, or --dry-run")
        configs = [(path.name, chat_for(load_settings(path))) for path in (args.a, args.b)]

    rows = [run_config(name, chat, cases) for name, chat in configs]
    print_table(rows)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
