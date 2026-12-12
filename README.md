# Tax Agent

Tax Agent guides an assistant through a tax interview and sends the completed record to a preparer for review. It covers federal intake and California topics for tax year 2025, plus a shorter Form 8843 interview for international students.

**Use fictional data only.** This educational prototype does not file returns or provide final tax advice. A preparer must verify the answers, flags and sources.

[Local installation](#local-installation) · [Sample interview](#sample-interview) · [AI and live retrieval](#ai-and-live-retrieval) · [Troubleshooting](#troubleshooting)

## Local installation

The local demo supports guided interviews, prebuilt IRS and California FTB passages, interview history, PDF exports and preparer review. It runs with SQLite and needs no API key, PostgreSQL server or Ollama installation.

### 1. Get the project

Use Python 3.13 with pip and venv, a web browser and Git if cloning. The Docker image uses Python 3.12. If you downloaded a ZIP, extract it and open a terminal in the directory containing `requirements-server.txt`. Otherwise run the following commands.

```sh
git clone https://github.com/Paralyz3dz/EE542-Finalproject.git
cd EE542-Finalproject
```

### 2. Install the web service

Create a fresh virtual environment on your machine. Run all commands from the repository root. The examples use the virtual environment's interpreter directly, so activation is optional.

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-server.txt
```

**macOS or Linux**

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-server.txt
```

`requirements-server.txt` covers the web service and MCP server. The broader `requirements.txt` includes offline processing and model development tools.

### 3. Configure the demo

In a fresh checkout, create a plain text file named `.env` beside `README.md` with these three lines.

```dotenv
TAX_AGENT_MODE=local
TAX_AGENT_RETRIEVAL=off
TAX_AGENT_LLM=off
```

If you already have a configured `.env`, preserve it and use a separate checkout for the demo. Start with a shell that has no exported provider credentials or database settings. Shell variables take precedence over `.env`. Keep secrets out of Git.

### 4. Start and verify the server

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.app.api:app --host 127.0.0.1 --port 8000
```

**macOS or Linux**

```sh
.venv/bin/python -m uvicorn src.app.api:app --host 127.0.0.1 --port 8000
```

Keep the terminal open. Visit [the health endpoint](http://127.0.0.1:8000/healthz). With the bundled evidence and the demo configuration, expect this response.

```json
{"status":"ok","mode":"local","llm":false,"llm_provider":"openai","chat":false,"guide_passages":154}
```

A **Chat agent unavailable** warning is expected without a provider. The interview and review pages still work. Open [the interview](http://127.0.0.1:8000/interview) to begin. Press **Ctrl+C** in the terminal to stop the server.

Local mode skips sign-in. Keep it on `127.0.0.1`. The preparer page can see all interviews stored on this instance.

## Sample interview

This six-answer example follows a fictional F-1 student's case through review. Open [Interview](http://127.0.0.1:8000/interview), select **International student: Form 8843** and choose **Start interview**.

| Question topic | Answer |
| --- | --- |
| U.S. citizen for the full year | No |
| Green card held during 2025 | No |
| Student visa | F visa |
| Followed visa requirements | Yes |
| More than five calendar years as a student, teacher or trainee | No |
| Took steps toward a green card in 2025 | No |

1. Review the summary and select **Download summary PDF**. For this case, **Draft Form 8843** opens a separate form with a review checklist. Drafting the form is optional.
2. Select **Submit to preparer** and add an optional note. A completed interview stays under **In progress** until submission.
3. Open [Preparer](http://127.0.0.1:8000/preparer) in a second tab. Choose **Waiting for review** and open the submitted record.
4. Inspect the answers, flags and sources. Select **Download review PDF**, then **Approve**. Confirm that the record appears under **Approved**. To request corrections instead, choose **Return to assistant** and enter a note.

### Full tax intake

Choose **Full tax intake**, optionally prioritize topics and start the interview. Use quick answers or enter the requested value. The playbook selects follow-up questions from previous answers and flags cases for review. Check the requested documents and supporting passages as you proceed. Submit the completed summary using the same review steps.

Use **Interview history** to reopen, rename or delete interviews. Local history follows a browser cookie, so use the same browser profile and hostname. SQLite stores records in `logs/interviews.sqlite3` across restarts. Set `TAX_AGENT_INTERVIEW_DB_PATH` for another file or `TAX_AGENT_INTERVIEW_DATABASE_URL` for a PostgreSQL interview store. The latter needs permission to create tables and indexes.

## AI and live retrieval

| Capability | Required services |
| --- | --- |
| Guided interview, bundled passages, review and PDFs | Local web service |
| Free-text answer interpretation and document extraction | Configured language model |
| Live passage search | PostgreSQL with pgvector and a populated corpus, plus Ollama |
| In-interview tax questions and chat with live sources | Configured language model and live search |

### Configure the services

Use [.env.example](.env.example) as a reference. Edit the existing entries in `.env` and replace the sample credentials. Restart Uvicorn after changes. The example uses OpenAI. For another OpenAI-compatible provider, set `LLM_BASE_URL` and choose a model it serves. `LLM_EXTRACT_MODEL` can override the document reader.

```dotenv
TAX_AGENT_MODE=local
TAX_AGENT_LLM=on
LLM_API_KEY=your-provider-key
LLM_MODEL=gpt-4o-mini
TAX_AGENT_RETRIEVAL=on
DATABASE_URL=postgresql://user:password@localhost:5432/taxagent
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBEDDING_MODEL=qwen3-embedding:0.6b
EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B
```

`DATABASE_URL` points to the **knowledge base**. Interview records can continue using SQLite. For model-assisted intake without live search, leave `TAX_AGENT_RETRIEVAL=off`. The bundled guide passages remain available.

Start Ollama and run `ollama pull qwen3-embedding:0.6b`. Document and query vectors must use the same model and 1024 dimensions. [config/settings.json](config/settings.json) selects the `rag_materials_v3` corpus. If your database already contains this corpus and its cosine HNSW index, skip the build.

### Build a new knowledge base

The repository includes the original documents and prebuilt interview passages. Live search requires a separate database import. The following commands use `python` from the activated virtual environment. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash.

1. Create a dedicated PostgreSQL database with pgvector available. Connect to that database and run [src/db/schema.sql](src/db/schema.sql) with permission to enable `vector` and create tables. The loader uses `public.chunks` and `public.tax_tables` as templates.
2. Confirm `DATABASE_URL` points to the intended database. The final command below creates versioned tables and indexes and refuses existing targets. The embedding step checks the Ollama model digest against the recorded baseline.
3. Run the [23-source processing pipeline](docs/knowledge-base-processing.md) from the repository root.

```sh
python -m pip install pymupdf==2.1 beautifulsoup4 pdfplumber
python -m src.rag.materials --out data/processed/materials-v3
python -m eval.check_materials --input data/processed/materials-v3 --out data/processed/materials-v3-audit
python -m src.rag.embed_materials --env-file .env --input data/processed/materials-v3
python -m src.db.load_materials --env-file .env --input data/processed/materials-v3 --corpus rag_materials_v3
```

### Verify and use live search

```sh
python -m src.rag.retriever "Who must file a federal income tax return?"
```

Check for passages with citations and chunk IDs. Retrieval combines HNSW vector search and BM25 keyword search using reciprocal rank fusion. Listwise reranking selects up to five passages. If reranking fails, the fused order supplies the results. Ranking scores are relative, not confidence probabilities.

- **Ask a question** in the interview reply box. Check the cited passages or the message explaining that evidence is insufficient. Prebuilt guide passages alone do not verify live search.
- **Upload fictional documents** using **+** beside the reply box. Select up to ten files, each up to 10 MB. Supported formats include text-based PDF, PNG, JPEG and UTF-8 text. Use the configured tax year. Extraction starts on selection and can send text or images to the provider. Choose **Send** to apply the results. Manual answers take priority.
- **Run the CLI** with `python -m src.agent`. The web interface integrates tax questions into the interview. A separate chat client can call `POST /api/v1/chat` with `{"message":"Who must file?","session_id":null}` and reuse the returned session ID.
The interview database stores chat sessions in `chat_sessions` across restarts and workers. Sessions expire after 24 hours of inactivity. On HTTP 404, start a new session with `session_id: null`. Concurrent messages to one session can trigger a retry against the updated conversation. A second collision returns HTTP 409.

Staged answers are stored for 24 hours as JSON files in `staged` beside the SQLite file (`/data/staged` in Docker). Set `TAX_AGENT_STAGING_DIR` to change the directory. Deleting an interview removes its staged answers. Interview history includes filenames and applied answers. The service does not retain the original uploads.

See [model providers and data sharing](docs/llm-providers.md) for Ollama, vLLM and other compatible servers. Use `scripts/compare_models.py` to compare two configurations on replay cases.

## Interview API

Use `/api/v1` for new integrations. The unversioned `/api` routes remain available for older clients. The [API reference](http://127.0.0.1:8000/docs) and [OpenAPI schema](http://127.0.0.1:8000/openapi.json) return HTTP 404 in public mode unless a preparer is signed in.

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/v1/playbooks` | | available scenarios |
| POST | `/api/v1/interviews` | `{"scenario": "intake", "document_ids": []}` | first unanswered question or summary + sidebar snapshot |
| POST | `/api/v1/interviews/{id}/answer` | `{"answer": "yes", "document_ids": []}` | sends text, staged files, or both, then returns the next question or summary |
| POST | `/api/v1/interview-documents` | multipart form with one or more `files` parts | per-file extraction status and staged IDs |
| DELETE | `/api/v1/interview-documents/{document_id}` | | removes a staged file's extracted answers |
| PUT | `/api/v1/interviews/{id}/documents` | `{"document_ids": ["..."]}` | syncs the active attachments and returns the current question or summary |
| GET | `/api/v1/interviews/{id}` | | snapshot + full history |
| GET | `/api/v1/interviews/{id}/summary.pdf` | | PDF summary of a completed interview in this browser |
| GET | `/api/v1/interviews` | | this browser's interview history |
| POST | `/api/v1/interviews/{id}/submit` | `{"note": ""}` | move a completed web interview to the review queue |
| DELETE | `/api/v1/interviews/{id}` | | delete one of this browser's interviews and its staged uploads (204; 404 if not yours) |
| GET | `/api/v1/preparer/interviews?status=waiting_for_preparer` | | interviews waiting for review (web and MCP), newest first |
| GET | `/api/v1/preparer/interviews/{id}` | | snapshot, history, source, summary, question labels |
| GET | `/api/v1/preparer/interviews/{id}/summary.pdf` | | full PDF review of the selected web or MCP interview, including in-progress interviews |
| POST | `/api/v1/preparer/interviews/{id}/decision` | `{"approve": true, "note": ""}` | preparer decision on any interview |
| GET | `/api/v1/preparer/interviews/{id}/export.json` | | the interview as structured JSON (format: `docs/export.schema.json`); no uploaded file contents or Form 8843 details |
| DELETE | `/api/v1/preparer/interviews/{id}` | | delete any interview and its staged uploads; each deletion writes an audit log line (id, who, when) |

## Verification and troubleshooting

With the virtual environment activated, check the bundled evidence and run the interview API tests. The tests substitute external services. The current evidence file covers 154 of 154 questions.

```sh
python -m src.workflow.guide_evidence check
python -m unittest discover -s tests -p test_interview_api.py
```

| Symptom | What to check |
| --- | --- |
| Python executable missing after moving the project | Create a fresh environment with an installed Python 3.13 interpreter. Use a different environment directory if the old one is still needed. |
| Port 8000 is occupied | Start with `--port 8001` and update the browser URLs accordingly. |
| Chat returns HTTP 503 | Expected in the demo. For AI mode, check the provider settings and restart the server. |
| Guide passages are missing | Check `data/processed/guide_evidence.json` and run the evidence check above. |
| Live search fails | Check Ollama, the model tag, the selected database, the corpus version and the HNSW index. Run the retriever directly to isolate failures. |
| Interview missing from review queue | Submit the summary and check **Waiting for review** on the same server. |

## Project reference

| Location | Purpose |
| --- | --- |
| [src/app](src/app) | FastAPI endpoints, web pages, access control and PDF exports |
| [playbooks](playbooks) and [src/workflow](src/workflow) | Interview questions, conditional logic, escalation rules and summaries |
| [src/llm](src/llm) | Provider calls and answer normalization |
| [src/rag](src/rag) and [src/db](src/db) | Document processing, retrieval, corpus loading and interview storage |
| [config](config) and [data/raw](data/raw) | Settings, source inventory and official documents |
| [tests](tests) and [eval](eval) | Automated checks, evaluation scripts and recorded results |

Explore the [interactive API documentation](http://127.0.0.1:8000/docs) while the server is running. For public deployment, follow the [Docker and HTTPS guide](docs/deploy.md) to configure sign-in, preparer accounts, invite codes and model-call limits. See the [MCP setup guide](docs/mcp.md) to run interviews from an external assistant.

See the [testing guide](docs/testing.md) for CI and browser tests. Further reading includes the [system architecture](docs/architecture.md), [playbook validation](docs/validation.md), [knowledge base and retrieval comparisons](docs/knowledge-base.md), [evaluation results](eval/README.md) and [demo script](docs/demo.md).
