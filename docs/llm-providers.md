# Model providers

The web service and the MCP server talk to a model through one function, `chat_json()` in
`src/llm/client.py`, plus the chat agent in `src/agent.py`. Both use the OpenAI API format, so any
server that speaks it works: OpenAI, a local Ollama, a vLLM server, or a hosted service such as
OpenRouter. You change providers in `.env`; no code changes.

| Variable | Meaning | Default |
|---|---|---|
| `LLM_BASE_URL` | Server address, ending in `/v1`. Empty means api.openai.com | empty |
| `LLM_API_KEY` | Key for that server. May be empty when `LLM_BASE_URL` is set (local servers need none) | empty |
| `LLM_MODEL` | Model for the chat agent, and for JSON calls unless `LLM_EXTRACT_MODEL` is set | `gpt-4o-mini` |
| `LLM_EXTRACT_MODEL` | Model for JSON calls: note reader, tax questions, document reading | `LLM_MODEL` |
| `LLM_TIMEOUT_SECONDS` | Seconds per call before it counts as failed (no automatic retries) | `30` |
| `TAX_AGENT_LLM` | `off` = never call a model; exact answers only | `on` |

The old `OPENAI_*` names still work. `/healthz` reports `"llm_provider": "openai"` or `"custom"`,
never the URL or the key.

## When the model is slow or down

Every model failure (timeout, network error, bad reply, daily limit reached) becomes
`LLMUnavailable`, and every caller falls back to rules only:

- An answer the rules cannot read gets the message "could not read the note automatically ...
  please enter the value directly". It is the same message as when the daily limit is spent. Exact
  answers ("yes", "single", "12000") still move the interview on.
- A tax question in the reply box is answered with "Tax Q&A is currently unavailable." instead of
  failing; a reply that is not a question is treated as an ordinary answer.
- Document reading marks that file "Extraction is temporarily unavailable. Try this file again."
  The other files and the interview carry on, and you can type the values in.

None of these returns an error page.

## OpenAI

```dotenv
LLM_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini
# LLM_BASE_URL stays empty
```

## Ollama (local)

Install Ollama, pull a model that handles JSON output well, and point the service at its
OpenAI-compatible endpoint:

```powershell
ollama pull qwen2.5:7b-instruct
```

```dotenv
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=
LLM_MODEL=qwen2.5:7b-instruct
LLM_TIMEOUT_SECONDS=60     # local models on a laptop are slower
```

In Docker, `localhost` is the container itself. Use `http://host.docker.internal:11434/v1` (Docker
Desktop) or the host's address.

Document reading sends page images, so it needs a vision model (for example `qwen2.5vl`). With a
text-only model, keep document uploads to text PDFs or leave them off.

## vLLM (self-hosted)

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000
```

```dotenv
LLM_BASE_URL=http://<vllm-host>:8000/v1
LLM_API_KEY=            # or the value of vllm serve --api-key, if you set one
LLM_MODEL=Qwen/Qwen2.5-7B-Instruct
```

The web service also listens on port 8000 by default. Run one of them on another port when both
are on the same machine.

## Where the data goes

Whatever `LLM_BASE_URL` points at receives the following. With OpenAI or another hosted service,
the data leaves your machine. With Ollama or vLLM on your own hardware, it stays there.

| Feature | What is sent |
|---|---|
| Note reader | The question, the fact's name, type and options, and the client's answer text |
| Tax questions in the interview | The question, the client's message, and retrieved official passages |
| Document reading | Text or page images of the uploaded file |
| Chat agent (`/api/v1/chat`) | The conversation and retrieved passages |
| Listwise reranking (live retrieval) | The search query and candidate passages |

Never sent: Form 8843 details typed on the form page, and sign-in data. Query embeddings for
retrieval go to `OLLAMA_BASE_URL`, a separate setting.

Use fictional or redacted data with any hosted provider.

## Comparing two configurations

`scripts/compare_models.py` replays the cases in `tests/cases/` under two configurations and reports
each one's accuracy, latency and number of model calls. See the docstring at the top of the script.
