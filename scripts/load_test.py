"""
load_test.py: N simulated clients each run one whole interview at the same time.

Start the server with the fake note reader (no model calls; each free-text answer sleeps 1.5 s):

    $env:TAX_AGENT_MODE="local"; $env:TAX_AGENT_RETRIEVAL="off"; $env:TAX_AGENT_FAKE_LLM_DELAY="1.5"
    $env:TAX_AGENT_INTERVIEW_DB_PATH="$env:TEMP\\load-test.sqlite3"
    python -m uvicorn src.app.api:app --port 8010

then, in another terminal:

    python scripts/load_test.py --url http://127.0.0.1:8010 --users 10 25 50
    python scripts/load_test.py --url https://example.org --users 10 --invite-code demo-1   # public mode

Each simulated client has its own cookies (so its own interviews) and does:
    sign in (public mode only) -> start ca_w2_side_gig -> 3 free-text answers -> submit
The three answers are free text, so each one goes through the note reader (the fake one sleeps). When
an answer falls back (the server asks for the exact value), the client sends the exact value, as a
person would, so every interview can still be submitted; that adds one request.

Reported per run: requests, errors (non-2xx or a failed connection) and error rate, fallbacks (answers
that came back 200 asking for the exact value because the note reader was skipped, e.g. every model
slot stayed busy past LLM_QUEUE_TIMEOUT_SECONDS), throughput
(successful requests per second of wall time), and p50 / p95 / p99 latency of the answer requests
and of all requests. Uses only httpx (already a dependency) and asyncio.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
import json
import math
import time

import httpx

# (free text the note reader must read, the exact value a client types when asked to enter it directly)
ANSWERS = [("I'm not married and live by myself", "single"), ("yes, I tutor on weekends", "yes"),
           ("around a thousand dollars", "1000")]


@dataclass
class Result:
    latencies: dict[str, list[float]] = field(default_factory=lambda: {"start": [], "answer": [], "submit": []})
    requests: int = 0
    errors: int = 0
    fallbacks: int = 0
    finished: int = 0


async def timed(result: Result, kind: str, call) -> httpx.Response | None:
    result.requests += 1
    started = time.perf_counter()
    try:
        response = await call
    except httpx.HTTPError:
        result.errors += 1
        return None
    result.latencies[kind].append(time.perf_counter() - started)
    if not response.is_success:
        result.errors += 1
        return None
    return response


async def one_client(base: str, result: Result, invite_code: str | None, timeout: float) -> None:
    async with httpx.AsyncClient(base_url=base, timeout=timeout) as http:
        try:
            if invite_code:
                await http.post("/api/v1/login", json={"invite_code": invite_code})
            else:
                await http.get("/interview")  # sets the browser cookie that owns the interview
        except httpx.HTTPError:
            result.requests += 1
            result.errors += 1
            return
        started = await timed(result, "start", http.post("/api/v1/interviews", json={"scenario": "ca_w2_side_gig"}))
        if started is None:
            return
        iid = started.json()["state"]["interview_id"]
        output = started.json()["output"]
        for text, exact in ANSWERS:
            if output.get("type") == "summary":
                break
            answered = await timed(result, "answer", http.post(f"/api/v1/interviews/{iid}/answer", json={"answer": text}))
            if answered is None:
                return
            output = answered.json()["output"]
            if output.get("type") == "error":
                # 200, but the note reader was skipped (e.g. no free model slot): like a client, type the exact value
                result.fallbacks += 1
                answered = await timed(result, "answer",
                                       http.post(f"/api/v1/interviews/{iid}/answer", json={"answer": exact}))
                if answered is None:
                    return
                output = answered.json()["output"]
        if await timed(result, "submit", http.post(f"/api/v1/interviews/{iid}/submit", json={"note": ""})):
            result.finished += 1


def percentile(values: list[float], share: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(share * len(ordered)) - 1))]


async def run(base: str, users: int, invite_code: str | None, timeout: float) -> dict:
    result = Result()
    started = time.perf_counter()
    await asyncio.gather(*(one_client(base, result, invite_code, timeout) for _ in range(users)))
    wall = time.perf_counter() - started
    every = [value for values in result.latencies.values() for value in values]
    answers = result.latencies["answer"]
    return {
        "users": users, "finished": result.finished, "requests": result.requests, "errors": result.errors,
        "fallbacks": result.fallbacks,
        "error_rate": result.errors / result.requests if result.requests else 0.0,
        "wall_s": wall, "throughput_rps": (result.requests - result.errors) / wall if wall else 0.0,
        "answer_p50_s": percentile(answers, .50), "answer_p95_s": percentile(answers, .95),
        "answer_p99_s": percentile(answers, .99),
        "all_p50_s": percentile(every, .50), "all_p95_s": percentile(every, .95), "all_p99_s": percentile(every, .99),
    }


def print_table(rows: list[dict]) -> None:
    header = ["users", "done", "requests", "errors", "fallbacks", "rps", "answer p50/p95/p99 s", "all p50/p95/p99 s", "wall s"]
    lines = [header] + [[
        str(r["users"]), str(r["finished"]), str(r["requests"]), f"{r['errors']} ({r['error_rate']:.0%})",
        str(r["fallbacks"]),
        f"{r['throughput_rps']:.2f}",
        f"{r['answer_p50_s']:.1f} / {r['answer_p95_s']:.1f} / {r['answer_p99_s']:.1f}",
        f"{r['all_p50_s']:.1f} / {r['all_p95_s']:.1f} / {r['all_p99_s']:.1f}", f"{r['wall_s']:.1f}",
    ] for r in rows]
    widths = [max(len(line[i]) for line in lines) for i in range(len(header))]
    for i, line in enumerate(lines):
        print("  ".join(cell.ljust(width) for cell, width in zip(line, widths)))
        if i == 0:
            print("  ".join("-" * width for width in widths))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8010")
    parser.add_argument("--users", type=int, nargs="+", default=[10, 25, 50], help="one run per number")
    parser.add_argument("--invite-code", help="client invite code (public mode)")
    parser.add_argument("--timeout", type=float, default=300, help="seconds per request before it counts as an error")
    parser.add_argument("--json", help="also write the results to this file")
    args = parser.parse_args(argv)
    try:
        health = httpx.get(args.url.rstrip("/") + "/healthz", timeout=5).json()
    except (httpx.HTTPError, ValueError):
        print(f"No server answers at {args.url}. Start it first (see the top of this file), in its own terminal,")
        print("with the TAX_AGENT_* / LLM_* variables set in that same terminal.")
        return 1
    print(f"server: mode={health.get('mode')}, note reader on={health.get('llm')}")
    rows = [asyncio.run(run(args.url.rstrip("/"), users, args.invite_code, args.timeout)) for users in args.users]
    print_table(rows)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as file:
            json.dump(rows, file, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
