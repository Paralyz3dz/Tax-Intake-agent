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

(filled in after the changes)
