<div align="center">

# Tax Intake Agent

**A digital clone of a tax preparer's intake interview.**
*AI understands. Rules decide. People confirm.*

[![CI](https://github.com/Paralyz3dz/Tax-Intake-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Paralyz3dz/Tax-Intake-agent/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-009688.svg)
![MCP](https://img.shields.io/badge/MCP-server-7c5cff.svg)

</div>

Tax Intake Agent runs the client interview the way an experienced preparer would: it decides what to ask
next and why, reads answers given in plain English, shows the official IRS or California FTB text behind
every question, flags the cases that need a professional, and hands the preparer a reviewable file. It covers
federal and California individual returns for tax year 2025, including international students (Form 8843).

The preparer's know-how lives in **playbooks** written as JSON. A hand-written **workflow engine** runs them:
code decides the flow, a language model only proposes values, and a person confirms anything that matters.

## Contents

- [Highlights](#highlights)
- [How it works](#how-it-works)
- [Design principles](#design-principles)
- [Quick start](#quick-start)
- [Using it](#using-it)
- [Bring your own AI assistant (MCP)](#bring-your-own-ai-assistant-mcp)
- [REST API](#rest-api)
- [Knowledge base tools](#knowledge-base-tools)
- [Configuration](#configuration)
- [Writing a playbook](#writing-a-playbook)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License](#license)

## Highlights

- **The model never gets the last word.** Deterministic rules parse every answer first. Only when they cannot
  does the model propose a value, and that proposal must pass the same rules or it is discarded. Prompt
  injection cannot write a fact the rules would reject.
- **Grounded in official text.** Agentic RAG over official IRS and California FTB publications, with tables
  stored whole for exact lookup: hybrid vector + BM25 retrieval, reciprocal rank fusion and listwise
  reranking, with follow-up searches when the evidence has gaps. Without enough evidence, it does not answer.
- **Citations are verified, not trusted.** A reference gets a check mark only when it matches a passage that
  retrieval actually returned. When retrieval is unavailable, nothing is marked as verified.
- **People confirm.** Anything computed (such as days present in the U.S.) is marked *Please confirm*. The
  final Form 8843 is enforced on the server: the API answers `409 Conflict` until every line is confirmed.
- **Playbooks as data.** Interview modules, questions and escalation rules are written in JSON. Conditions
  are plain equality checks, loaded as data and never executed. A new kind of client is a new playbook, not
  new code.
- **Bring your own AI.** An MCP server lets ChatGPT, Claude Desktop, Gemini CLI or Cherry Studio run the
  interview on the user's own subscription, while the engine still validates every answer.
- **Built to run in public.** Docker Compose with automatic HTTPS (Caddy), multiple workers sharing state
  through the database, invite codes, sign-in lockout, per-visitor and daily model budgets, and automatic
  expiry of old interviews.
- **Private by design.** The model sees one answer at a time. The interview never asks for a Social Security
  number, card or passport number, and Form 8843 personal details are typed on the page, used only to build
  the PDF, never stored and never sent to a model. The model provider is swappable for one running on site.

## How it works

Every answer passes three gates before anything is saved or signed.

```mermaid
flowchart LR
  C["Client answer<br/>(web page or AI assistant via MCP)"] --> R1{"Rules parse it"}
  R1 -- parsed --> F["Fact saved<br/>parsed_by = rules"]
  R1 -- "can't read it" --> M["Model proposes a value"]
  M --> R2{"Same rules check<br/>the proposal"}
  R2 -- valid --> F2["Fact saved<br/>parsed_by = model"]
  R2 -- invalid --> Q["Rejected:<br/>question asked again"]
  F --> E["Engine: escalations,<br/>documents, next question"]
  F2 --> E
  E --> P["Preparer review<br/>at a glance · approve / return"]
```

```mermaid
flowchart LR
  A["Assistant<br/>/interview"] -->|REST| API["FastAPI<br/>src/app"]
  H["User's own AI<br/>(MCP host)"] -->|MCP| MCP["MCP server<br/>src/mcp_server"]
  PR["Preparer<br/>/preparer"] -->|REST| API
  API --> S["Interview service"]
  MCP --> S
  S --> EN["Workflow engine<br/>src/workflow"]
  EN --> PB["Playbooks<br/>playbooks/modules (JSON)"]
  EN -->|search| RAG["Hybrid retrieval<br/>PostgreSQL + pgvector"]
  S --> DB[("Interview store<br/>SQLite or PostgreSQL")]
```

1. The engine picks the next question in code: the first required, unknown fact whose conditions hold.
2. Each question shows why it is asked, the documents to request, and the official passages behind it.
3. The answer passes the gates above. Escalation rules raise flags for the preparer as answers arrive.
4. Clients can attach W-2s, 1099s and other documents; extracted values fill the matching questions.
5. At the end, the preparer gets a summary, a full interview record, a review PDF and a structured JSON
   export, and approves or returns the case.

## Design principles

- **Code decides the flow.** The next question comes from the playbook, never from the model.
- **The model proposes, rules validate.** A model may suggest a value; only code accepts it.
- **Numbers come from code or official documents.** The model calculates nothing.
- **Cite only what was retrieved.** Playbook references stay "to verify" until retrieval finds them.
- **A person signs off.** Computed values need confirmation, and every case ends with a preparer's decision.
- **Fictional data only.** Keys live in `.env`, which is never committed (IRC § 7216).

## Quick start

Requires Python 3.12.

```bash
git clone https://github.com/Paralyz3dz/Tax-Intake-agent.git
cd Tax-Intake-agent
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-server.txt
cp .env.example .env                   # Windows: copy .env.example .env
```

**Minimal run (no database, no model key).** Set these in `.env`, then start the server:

```dotenv
TAX_AGENT_MODE=local
TAX_AGENT_RETRIEVAL=off
TAX_AGENT_LLM=off
```

```bash
python -m uvicorn src.app.api:app --reload
```

Open http://127.0.0.1:8000. In this mode the interview accepts exact answers (buttons, values, options).

**Full stack.** Add a model and the knowledge base to `.env`:

```dotenv
TAX_AGENT_RETRIEVAL=on
TAX_AGENT_LLM=on
LLM_API_KEY=...                         # or OPENAI_API_KEY; empty is fine for a local LLM_BASE_URL
LLM_MODEL=...
LLM_BASE_URL=                           # optional: Ollama, vLLM or another compatible endpoint
DATABASE_URL=postgresql://...           # PostgreSQL with pgvector
OLLAMA_BASE_URL=http://localhost:11434  # query embeddings (qwen3-embedding:0.6b)
```

Building the knowledge base is described in [docs/knowledge-base-processing.md](docs/knowledge-base-processing.md)
and [docs/knowledge-base-import.md](docs/knowledge-base-import.md).

**Docker.**

```bash
docker compose up -d --build                                       # app on 127.0.0.1:8000
docker compose --profile https --profile retrieval up -d --build   # + Caddy HTTPS and Ollama
```

A step-by-step public deployment (AWS Lightsail, HTTPS, invite codes, spending caps, backups) is in
[docs/deploy.md](docs/deploy.md).

## Using it

| Page | Who | What |
|---|---|---|
| `/interview` | assistant or client | One intake for every client: optional topics to ask first, then one question at a time with its purpose, documents and official passages; summary PDF at the end |
| `/form-8843?interview=<id>` | international student | Form 8843 draft from the interview; each line is *Filled*, *Please confirm* or *You write this*; review copy with a checklist, then the final pages to sign and mail |
| `/preparer` | preparer | Every interview by status from the web and from MCP; *Review at a glance* (who read each answer, how long the client took, what needs attention), full record, review PDF, JSON export, approve or return |

Topic modules open automatically from the answers: `side_gig`, `family`, `retiree`, `rental` and `student`
(Pub 970, Pub 519, Pub 4012, Form 8843). A background note such as "F-1 student, works as a TA" moves the
matching questions to the front.

**In the interview**

- **Attach documents.** Select **+** beside the answer box to add text-based PDFs, PNG or JPG images, or text
  files. Extracted values answer the matching questions, and answers typed by hand take priority. Original
  files and their full content are not kept in the interview; only the extracted answers and file names are.
- **Ask a tax question.** Type it in the reply box. The assistant searches the official passages, runs
  follow-up searches when the first results leave gaps, and cites the passages it used.
- **Pick up where you left off.** **Interview history** reopens, renames or deletes saved interviews.
  History is scoped to the browser through an HTTP-only cookie.
- **Hand it over.** **Submit to preparer** sends a completed interview, with an optional note, to the review
  queue. **Download summary PDF** exports the collected data; the preparer's **Download review PDF** adds the
  questions and answers, follow-up items, sources and the full interview record.

## Bring your own AI assistant (MCP)

The MCP server lets the user's own model talk to the client while this engine keeps control of the flow.

| Tool | What it does |
|---|---|
| `list_topics` | Topics that can be asked first |
| `start_interview(priority, background)` | Starts an intake and returns the first question, its answer format, purpose and official text |
| `submit_answer(interview_id, answer, client_note)` | Sends one answer; returns the next question, or the summary when done |
| `get_interview(interview_id)` | Answers so far, escalations, documents to collect |
| `draft_form_8843(interview_id)` | Form 8843 lines the interview settles and what the student fills in on the web form |
| `lookup_official_text(query)` | Searches the IRS / FTB knowledge base |

```bash
python src/mcp_server/server.py --http 8765     # streamable HTTP at http://127.0.0.1:8765/mcp
```

Claude Desktop and other stdio hosts start the server themselves. Setup for ChatGPT, Claude Desktop, Gemini
CLI and Cherry Studio: [docs/mcp.md](docs/mcp.md). MCP interviews appear on `/preparer` next to web ones.

## REST API

Interactive reference at http://127.0.0.1:8000/docs (OpenAPI schema at `/openapi.json`). Every path also
works without `/v1` (`/api/interviews`, ...), so older clients keep working.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/playbooks` | Available interview types |
| `POST` | `/api/v1/interviews` | Start an interview |
| `POST` | `/api/v1/interviews/{id}/answer` | Answer the current question with text, attached documents, or both |
| `GET` | `/api/v1/interviews/{id}` | Snapshot and full history |
| `GET` | `/api/v1/interviews` | This browser's interview history |
| `GET` | `/api/v1/interviews/{id}/summary.pdf` | Summary PDF of a completed interview |
| `POST` | `/api/v1/interviews/{id}/submit` | Send a completed interview to the preparer, with an optional note |
| `DELETE` | `/api/v1/interviews/{id}` | Delete one of this browser's interviews and its staged uploads |
| `POST` | `/api/v1/interview-documents` | Upload documents for extraction |
| `PUT` | `/api/v1/interviews/{id}/documents` | Set the active attachments for an interview |
| `DELETE` | `/api/v1/interview-documents/{document_id}` | Remove a staged document's extracted answers |
| `GET` | `/api/v1/preparer/interviews?status=waiting_for_preparer` | Review queue from the web and MCP |
| `GET` | `/api/v1/preparer/interviews/{id}` | Snapshot, history, source and summary for review |
| `GET` | `/api/v1/preparer/interviews/{id}/summary.pdf` | Full review PDF |
| `GET` | `/api/v1/preparer/interviews/{id}/export.json` | Structured export ([schema](docs/export.schema.json)) |
| `POST` | `/api/v1/preparer/interviews/{id}/decision` | Approve or return, with a note |
| `DELETE` | `/api/v1/preparer/interviews/{id}` | Delete an interview, with an audit log entry |
| `POST` | `/api/v1/chat` | Tax questions as a conversation (`{"message": "...", "session_id": null}`) |

Chat sessions are stored in the database, so every worker sees them and they survive a restart; send the
returned `session_id` with the next message to keep the conversation.

## Knowledge base tools

These commands need the full `requirements.txt`, the knowledge base (`DATABASE_URL`) and Ollama.

```bash
python -m src.rag.retriever "Who must file a federal income tax return?"   # inspect hybrid retrieval
python -m src.agent                                                       # tax Q&A in the terminal
python -m src.rag.embed_chunks <snapshot.json>                            # document vectors with local Ollama
python -m src.workflow.guide_evidence build                               # prebuild passages for every question
python -m src.workflow.guide_evidence check                               # report questions without passages
```

Retrieval returns each passage's ID, citation and text with its vector, keyword and fused ranks. Prebuilt
guide passages ship with the Docker image, so interviews show official text without live retrieval.

## Configuration

All settings live in `.env` (template: [.env.example](.env.example)).

| Variable | Purpose |
|---|---|
| `TAX_AGENT_MODE` | `local` for development, `public` for a website with sign-in |
| `TAX_AGENT_RETRIEVAL` / `TAX_AGENT_LLM` | Turn the knowledge base and the model on or off |
| `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL` | Model provider: OpenAI or any OpenAI-compatible server ([guide](docs/llm-providers.md)) |
| `DATABASE_URL` | Knowledge base (PostgreSQL + pgvector) |
| `TAX_AGENT_INTERVIEW_DB_PATH` / `TAX_AGENT_INTERVIEW_DATABASE_URL` | Interview store: SQLite file or PostgreSQL |
| `TAX_AGENT_INVITE_CODES`, `TAX_AGENT_PREPARERS`, `TAX_AGENT_SESSION_SECRET` | Public-mode access for clients and preparers |
| `TAX_AGENT_LLM_CALLS_PER_VISITOR`, `TAX_AGENT_LLM_CALLS_PER_DAY` | Daily model-call budgets |
| `TAX_AGENT_RETENTION_DAYS` | Delete interviews not updated for this many days |
| `WEB_CONCURRENCY` | Number of worker processes |

## Writing a playbook

Each module in `playbooks/modules/<module>/` has a `module.json` (facts, conditions, escalation rules,
reminders, trigger words) and a `questions.json` (one question per fact, with its purpose, documents and
official source). Conditions are data:

```json
{
  "id": "esc_nonresident_student_f",
  "when": [
    { "fact": "student_visa_type", "equals": "f_visa" },
    { "fact": "exempt_student_more_than_5_years", "equals": false },
    { "fact": "visa_in_substantial_compliance", "equals": true }
  ],
  "reason": "Likely a nonresident alien (exempt student, Form 8843): Form 1040-NR needs a preparer certified in Foreign Student and Scholar tax law."
}
```

The test suite checks the structure of every module and runs complete interviews, so a new module is ready
when `python -m pytest tests/test_workflow.py` passes. Field reference: [playbooks/modules/README.md](playbooks/modules/README.md);
review process: [docs/validation.md](docs/validation.md).

## Project structure

```text
├── src/
│   ├── workflow/      # engine: next question, answer gates, escalations, summary
│   ├── app/           # FastAPI app, interview service, auth, limits, pages
│   ├── mcp_server/    # MCP server and tools
│   ├── rag/           # chunking, embeddings, hybrid retrieval, reranking
│   ├── llm/           # model client, answer reader, interview Q&A
│   ├── forms/         # Form 8843 plan, presence-day counting, PDF output
│   └── db/            # knowledge base and interview store
├── playbooks/modules/ # interview modules (JSON)
├── config/            # settings: tax year, retrieval and reranking options
├── data/              # official source PDFs (raw/) and processed passages (processed/)
├── eval/              # retrieval and Agentic RAG evaluations
├── tests/             # unit, adversarial and end-to-end tests
├── scripts/           # load test, model comparison, adversarial report, demo recording
├── deploy/            # Caddyfile
└── docs/              # architecture, deployment, MCP, knowledge base, testing
```

## Testing

```bash
pip install -r requirements-dev.txt
ruff check .
python -m pytest -q --ignore=tests/e2e        # no model, network or database needed
python scripts/adversarial_report.py           # adversarial suite as a report
playwright install chromium
RUN_E2E=1 python -m pytest tests/e2e -q        # end-to-end in a real browser
```

CI runs lint, unit tests, the adversarial report and the end-to-end suite on every push and pull request.
Details: [docs/testing.md](docs/testing.md).

## Documentation

| Topic | Document |
|---|---|
| Architecture and components | [docs/architecture.md](docs/architecture.md) |
| Deployment | [docs/deploy.md](docs/deploy.md) |
| MCP setup | [docs/mcp.md](docs/mcp.md) |
| Model providers | [docs/llm-providers.md](docs/llm-providers.md) |
| Knowledge base and retrieval | [docs/knowledge-base.md](docs/knowledge-base.md) |
| Performance | [docs/perf.md](docs/perf.md) |
| Playbook validation | [docs/validation.md](docs/validation.md) |
| Testing | [docs/testing.md](docs/testing.md) |

## Contributing

Issues and pull requests are welcome. Please keep every change covered by tests, run `ruff check .` and
`python -m pytest -q` before opening a pull request, and use fictional client data only.

## License

[MIT](LICENSE)

---

Tax Intake Agent supports the intake interview; it does not file returns or give final tax advice. A
licensed preparer reviews every case. Use fictional or redacted data only (IRC § 7216).
