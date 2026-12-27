# freeway-llm

A local OpenAI-compatible AI router (`http://localhost:8000/v1`) with automatic `429` failover across free-tier APIs (Groq, Gemini, OpenRouter), cloud GPUs, and local models (Ollama).

## Quickstart

```powershell
# Set any free-tier API keys you have
$env:GROQ_API_KEY="gsk_..."
$env:GEMINI_API_KEY="AIza..."
$env:OPENROUTER_API_KEY="sk-or-..."

# Start the local router
freeway start
```

Point any OpenAI-compatible client or coding agent at `http://127.0.0.1:8000/v1`:

```powershell
$env:OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
$env:OPENAI_API_KEY="freeway"
```

When one provider returns `429 Too Many Requests` (or `5xx` / `401`), `freeway-llm` places it in cooldown and **automatically retries on the next provider** mid-request—including SSE streaming.

## Roadmap

- **Phase 1 (Current):** FastAPI OpenAI-compatible proxy, automatic `429` failover + cooldowns, SSE streaming, SQLite usage logging.
- **Phase 2:** Modal free-tier GPU backend (`$30/mo` free compute credits) for hosting Qwen-Coder / DeepSeek-R1 with auto-sleep.
- **Phase 3:** React live dashboard for provider health, cooldowns, and tokens saved.
- **Phase 4:** First-class local downloaded model runner management.
