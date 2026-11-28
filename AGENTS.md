# AGENTS.md

## Tech Stack ($0, Zero Bloat)
- **Language**: Python 3.11+
- **Backend / API**: `fastapi`, `uvicorn[standard]`
- **Storage**: `sqlite3` (Python stdlib)
- **PDF Extraction**: `pymupdf` (`fitz`)
- **HTTP & Retries**: `httpx`, `tenacity`
- **Validation & Config**: `pydantic`, `python-dotenv`
- **AI SDK**: `google-genai` (`from google import genai`)
- **Frontend**: Single `static/index.html` (Vanilla JS + Tailwind CDN)

## Forbidden
- Docker, React, npm, Node.js, SQLAlchemy, Alembic, Redis, Celery, LangChain, LlamaIndex, or deprecated `google-generativeai`.

## Gemini SDK Rules
- Always use `from google import genai` and `from google.genai import types`.
- Read `MAP_MODEL` (`gemini-3.5-flash-lite`) and `REDUCE_MODEL` (`gemini-3.8-flash`) from `config.py`.
- Use `response_mime_type="application/json"` and `response_schema=<PydanticModel>` for structured JSON output.

## Architecture & Coding Standards
- Keep stages strictly separated: `stages/ingest.py`, `stages/extract.py`, `stages/summarize.py`, `stages/serve.py`, plus `config.py`, `storage.py`, `main.py`.
- Write clean, simple functions with type hints.
- Never hardcode API keys.
- Only create or edit files requested for the current slice, and include a minimal `if __name__ == "__main__":` test block in each module.
