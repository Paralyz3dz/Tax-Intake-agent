# Concurrency: measurements

How many clients can answer at the same time before they wait on each other. Measured with
`scripts/load_test.py`: N simulated clients each start an interview (`ca_w2_side_gig`), give three
free-text answers and submit, all at once. Free text goes through the note reader, which here is a
fake one (`TAX_AGENT_FAKE_LLM_DELAY=1.5`): it sleeps 1.5 s instead of calling a model, so the numbers
show the server, not a provider.

Setup: one machine (Intel i7-14700F, 28 logical processors, Windows 11, Python 3.12), SQLite in a
temporary file, `TAX_AGENT_RETRIEVAL=off`, uvicorn on the same machine as the load generator.
Each client sends 5 requests (start, 3 answers, submit). One client alone takes 4.8 s.

"answer" is the latency of the three answer requests (the ones that call the note reader);
"all" includes start and submit. Times in seconds.

## Before

1 worker, code as on `feat/api-v1`.

| Clients | Requests | Errors | Throughput (req/s) | answer p50 / p95 / p99 | all p50 / p95 / p99 | Wall time |
|---|---|---|---|---|---|---|
| 10 | 50 | 0 | 1.07 | 15.1 / 16.6 / 21.1 | 9.1 / 16.6 / 21.1 | 46.7 |
| 25 | 125 | 0 | 1.07 | 37.8 / 39.3 / 49.8 | 22.7 / 39.3 / 42.3 | 116.7 |
| 50 | 250 | 0 | 1.07 | 74.0 / 78.5 / 108.7 | 40.8 / 77.0 / 102.6 | 233.2 |

Throughput stays at 1.07 requests per second whatever the number of clients, and latency grows in
step with it: the server handles one answer at a time. `InterviewService` holds one lock for every
interview, and it keeps that lock while the note reader runs (`answer()` -> `_step()` ->
`record_answer()` -> normalizer). With 1.5 s per answer, 50 clients wait in one line.

## After

Same setup and script, code as on `perf/concurrency`, default `LLM_MAX_CONCURRENCY=8`.
"Fallbacks" are answers that came back asking for the exact value because no model slot freed up
within `LLM_QUEUE_TIMEOUT_SECONDS` (10 s); there were none.

1 worker (`WEB_CONCURRENCY=1`):

| Clients | Requests | Errors | Fallbacks | Throughput (req/s) | answer p50 / p95 / p99 | all p50 / p95 / p99 | Wall time |
|---|---|---|---|---|---|---|---|
| 10 | 50 | 0 | 0 | 6.68 | 1.5 / 2.9 / 2.9 | 1.5 / 2.9 / 2.9 | 7.5 |
| 25 | 125 | 0 | 0 | 6.79 | 4.5 / 5.9 / 6.0 | 3.2 / 5.5 / 6.0 | 18.4 |
| 50 | 250 | 0 | 0 | 7.08 | 9.0 / 10.5 / 10.5 | 5.9 / 10.5 / 10.5 | 35.3 |

2 workers (`WEB_CONCURRENCY=2`, both on the same SQLite file):

| Clients | Requests | Errors | Fallbacks | Throughput (req/s) | answer p50 / p95 / p99 | all p50 / p95 / p99 | Wall time |
|---|---|---|---|---|---|---|---|
| 10 | 50 | 0 | 0 | 8.10 | 1.5 / 1.5 / 1.5 | 1.5 / 1.5 / 1.5 | 6.2 |
| 25 | 125 | 0 | 0 | 11.45 | 1.6 / 3.0 / 3.0 | 1.5 / 3.0 / 3.0 | 10.9 |
| 50 | 250 | 0 | 0 | 10.93 | 4.5 / 6.0 / 6.1 | 3.0 / 6.0 / 6.0 | 22.9 |

After each run every interview was checked in the database: all submitted, each with exactly its
three answers, so no write was lost.

At 50 clients, the median answer went from 74.0 s to 9.0 s with one worker (8x faster) and to 4.5 s
with two (16x). Throughput went from 1.07 to 7.1 and 10.9 requests per second.

## What changed and why it is faster

Before, one lock covered every interview and was held during the model call, so only one answer in
the whole site could be read at a time. Now:

1. **A lock per interview, never held during a model call.** A request reads its interview under that
   interview's lock, releases it, calls the model, then locks again to write. The write checks the
   store's version number: if someone else saved the interview in between, the change is redone
   once on the newer copy, and a second clash gives the existing "The interview changed..." error.
   Different interviews no longer wait on each other at all.
2. **At most `LLM_MAX_CONCURRENCY` model calls at once per worker** (default 8). This is now the limit
   you see: 8 slots of 1.5 s is about 5.3 answers per second per worker, which is why one worker
   levels off near 7 requests per second and the 50-client median is 9 s (the answers queue for a
   slot). The cap is deliberate: it keeps a burst of clients from flooding the model provider. A call
   that cannot get a slot within `LLM_QUEUE_TIMEOUT_SECONDS` falls back to rules only, the same way
   as a spent daily budget.
3. **Several workers can run safely.** Model-call counts, sign-in failures and chat sessions moved from
   process memory to the interview database (tables `llm_calls`, `login_failures`, `chat_sessions`),
   and staged uploads to files in `/data/staged`, so every worker sees the same state. Each worker
   has its own 8 model slots, so two workers double the ceiling; with 10 clients every answer took
   just the 1.5 s of the model call.
4. SQLite runs in WAL mode (readers do not block the writer) and waits up to 10 s for a busy file;
   request handlers get a configurable thread pool (`TAX_AGENT_THREAD_POOL_SIZE`, default 40).

To go further: raise `LLM_MAX_CONCURRENCY` if the provider allows it, add workers
(`WEB_CONCURRENCY`), and move to PostgreSQL (`TAX_AGENT_INTERVIEW_DATABASE_URL`) when many workers
write at once, since SQLite takes one writer at a time.

These runs use a fake model on one machine. A real provider adds its own latency and rate limits;
rerun `scripts/load_test.py` against your deployment to see its numbers.
