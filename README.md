# NSE/BSE Concall Transcript Pipeline

An unattended, real-time Python pipeline that monitors BSE and NSE corporate announcements for target Indian equities, downloads earnings conference call transcript PDFs, extracts clean reading-order text, produces zero-hallucination structured summaries using Gemini Map-Reduce, and streams results live to a web dashboard over WebSockets.

Launched with a single command (`python main.py`), with zero external infrastructure dependencies.

---

## Overview & Architecture

```text
+-----------------------------------------------------------------------------------+
|                            Single-Process Runtime (main.py)                       |
|                                                                                   |
|  +------------------+     +---------------+     +--------------+     +----------+ |
|  | 1. Watch & Ingest| --> |  2. Extract   | --> | 3. Summarize | --> | 4. Serve | |
|  | stages/ingest.py |     |stages/extract |     |stages/summ.  |     |  & Stream| |
|  +------------------+     +---------------+     +--------------+     +----------+ |
|         |                        |                     |                  |       |
|         v                        v                     v                  v       |
|  BSE & NSE APIs          PyMuPDF (fitz)        Gemini Map-Reduce     FastAPI +    |
|  - Chrome headers        - Reading order       - Map: 3.5-flash-lite  - REST API  |
|  - Cookie warm-up        - Header/footer strip - Reduce: 3.8-flash    - /ws live  |
|  - 3-layer SQLite dedup  - ScannedPDFError     - Pydantic schema      - index.html|
|         |                                              |                  ^       |
|         +--------------------> SQLite (WAL) <----------+------------------+       |
|                              data/pipeline.db                                     |
+-----------------------------------------------------------------------------------+
```

### Why Single-Process Python + FastAPI + SQLite + Vanilla JS?

Instead of introducing Docker, Redis, Celery, PostgreSQL/SQLAlchemy, or a Node/React build step, the entire pipeline runs inside one Python 3.11+ process:

- **Zero operational overhead:** No message brokers, containers, or database migrations. `storage.init_db()` creates the SQLite schema in WAL mode on startup.
- **Background polling in FastAPI `lifespan`:** An `asyncio` task runs an immediate sweep on boot and then polls every `POLL_INTERVAL_SECONDS` (default `120`s).
- **Zero-build frontend:** A single `static/index.html` (Vanilla JS + Tailwind CDN) connects to `/ws` for live summary pushes and `/api/summaries` for initial state.

---

## Tracked Companies

Configured in `config.py` (`TARGET_COMPANIES`):

| Company | Sector | NSE Symbol | BSE Scrip Code |
|---|---|---|---|
| HDFC Bank Ltd | Banking | `HDFCBANK` | `500180` |
| Tata Consultancy Services Ltd | IT Services | `TCS` | `532540` |
| Maruti Suzuki India Ltd | Automobiles | `MARUTI` | `532500` |
| Sun Pharmaceutical Industries Ltd | Pharmaceuticals | `SUNPHARMA` | `524715` |
| Bharti Airtel Ltd | Telecom | `BHARTIARTL` | `532454` |
| Larsen & Toubro Ltd | Infrastructure | `LT` | `500510` |

---

## Setup & One-Command Run

### Prerequisites

- **Python 3.11+**
- A free **Gemini API key** (from Google AI Studio)

### Installation

1. **Create and activate a virtual environment:**

   ```bash
   python -m venv .venv

   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1

   # Linux / macOS
   source .venv/bin/activate
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and set your `GEMINI_API_KEY`. Defaults in `.env.example`:

   ```ini
   GEMINI_API_KEY=your_gemini_api_key_here
   MAP_MODEL=gemini-3.5-flash-lite
   REDUCE_MODEL=gemini-3.8-flash
   POLL_INTERVAL_SECONDS=120
   HOST=0.0.0.0
   PORT=8000
   DB_PATH=data/pipeline.db
   DATA_DIR=data
   ```

### Run

```bash
python main.py
```

### Endpoints

- **Dashboard UI:** `http://localhost:8000`
- **Live WebSocket Stream:** `ws://localhost:8000/ws`
- **List Summaries (JSON):** `GET http://localhost:8000/api/summaries`
- **Single Summary (JSON):** `GET http://localhost:8000/api/summaries/{id}`
- **Pipeline Health & Stats:** `GET http://localhost:8000/api/health`

---

## Key Design Decisions & Trade-Offs

### 1. BSE + NSE Scraping & Resilience
- **Browser-like headers & cookie warm-up:** Both exchanges reject bare HTTP clients. `stages/ingest.py` uses realistic Chrome `User-Agent` headers and warms up an `httpx.Client` against `https://www.nseindia.com` before querying `/api/corporate-announcements`.
- **BSE archive fallback:** BSE moves older attachments from `AttachLive/` to `AttachHis/`. `download_pdf()` automatically falls back to `AttachHis/` on a `404` from `AttachLive/`.
- **Payload & transcript validation:** Filings are filtered via `is_concall_transcript()` to exclude audio/video recordings, schedules, investor presentations, and "transcript will be uploaded" intimations. Downloaded bytes must start with `%PDF` magic bytes.
- **Retries & graceful degradation:** BSE JSON requests use `tenacity` exponential backoff (3 attempts on 429/5xx/transport errors). If NSE returns `401`, `403`, or `429` due to Akamai/rate-limiting, the poller logs a warning and continues using BSE results instead of failing the cycle. Polite `1.2s` sleeps separate exchange requests.

### 2. Cross-Exchange Deduplication
Companies routinely file the same transcript on both BSE and NSE. `storage.py` enforces three-layer deduplication in SQLite (with `PRAGMA journal_mode=WAL;`):
1. **`source_url`**: Exact URL match.
2. **`(nse_symbol, filing_date_bucket)`**: `YYYY-MM` monthly bucket match for `pending` or `processed` filings.
3. **`pdf_sha256`**: Byte-level SHA-256 hash of the downloaded PDF (if a newly downloaded PDF matches an existing hash, the duplicate file is deleted before recording).

### 3. Long-Context Handling & Zero-Hallucination Grounding
- **Paragraph-aware overlapping chunking:** `chunk_text()` splits extracted text on `\n\n` boundaries into ~4,500-word chunks with a ~250-word trailing overlap so speaker turns are never cut mid-sentence.
- **Two-tier Map-Reduce:**
  - **Map (`gemini-3.5-flash-lite`):** Extracts grounded `ChunkExtraction` facts per chunk with `1s` polite delays between calls, keeping free-tier RPM/TPM/RPD usage low.
  - **Reduce (`gemini-3.8-flash`):** Merges and deduplicates chunk extractions into a single `ConcallSummary`, with an automatic fallback chain (`gemini-3.8-flash` → `gemini-3.5-flash` → `gemini-3.5-flash-lite`) if the primary model returns transient errors.
- **Strict schema & deterministic Markdown:** Both Map and Reduce calls use `temperature=0.0`, `response_mime_type="application/json"`, and `response_schema=<PydanticModel>` via the `google-genai` SDK. Markdown files are rendered deterministically in Python (`render_markdown()`) from the validated `ConcallSummary` object—never free-form LLM prose.

### 4. Non-Blocking Real-Time Serving
PDF parsing (`extract_pdf_text`), Gemini API calls (`summarize_transcript`), file writes (`save_summary`), and SQLite queries all run inside `asyncio.to_thread(...)` in `stages/serve.py`. This keeps the FastAPI event loop responsive so `/api/health`, `/api/summaries`, and `/ws` heartbeats/broadcasts never stall during heavy transcript processing.

---

## Output Schema Notes

The `ConcallSummary` Pydantic model (`stages/summarize.py`) defines the canonical JSON output:

| Field | Type | Description |
|---|---|---|
| `company`, `scrip_code`, `nse_symbol` | `string` | Company identifiers |
| `quarter`, `call_date` | `string` | Fiscal quarter and call date (caller metadata or transcript-detected) |
| `source`, `source_url` | `string` | Exchange source (`BSE` / `NSE`) and PDF URL |
| `tldr` | `list[string]` | 3–5 concise executive takeaways |
| `management_commentary` | `list[string]` | Grounded management remarks and operational highlights |
| `guidance` | `list[string]` | Explicit forward-looking statements or outlook |
| `segment_performance` | `list[SegmentPerformance]` | `{ segment, notes }` |
| `key_metrics` | `list[KeyMetric]` | `{ metric, value, context }` |
| `notable_qa` | `list[NotableQA]` | `{ question, answer, asked_by }` |
| `risks` | `list[string]` | Disclosed risks, headwinds, or caveats |

Structuring `key_metrics`, `segment_performance`, and `notable_qa` as typed object lists (rather than unstructured prose) ensures units, context, and analyst attribution (`asked_by`) remain cleanly queryable for downstream consumers and UI tables.

---

## Sample Outputs

The `samples/` directory contains real pipeline outputs for **4 companies across distinct sectors** (raw downloaded PDF + generated `.json` + generated `.md`):

- `samples/BHARTIARTL/` — Bharti Airtel Ltd (Telecom)
- `samples/HDFCBANK/` — HDFC Bank Ltd (Banking)
- `samples/SUNPHARMA/` — Sun Pharmaceutical Industries Ltd (Pharmaceuticals)
- `samples/TCS/` — Tata Consultancy Services Ltd (IT Services)

---

## Limitations & Known Issues

- **Scanned / image-only PDFs:** If PyMuPDF extracts fewer than 200 characters (`ScannedPDFError`), the filing is marked `skipped_scanned` in SQLite and skipped rather than OCR'd.
- **Sequential cold-start latency:** Pending filings are processed sequentially (`run_poll_cycle`) with `1s` delays between Map chunks and `2s` delays between filings to respect free-tier Gemini rate limits.
- **Exchange API / anti-bot drift:** BSE (`AnnSubCategoryGetData`) and NSE (`corporate-announcements`) are undocumented web APIs; changes to response keys or stricter Akamai/WAF rules can break ingestion for an exchange.
- **Heuristic quarter/date & monthly bucket dedup:** When exchange metadata lacks the fiscal quarter, `summarize.py` relies on LLM-extracted `detected_quarter` / `detected_call_date`. Additionally, `YYYY-MM` dedup assumes a company does not hold two distinct earnings calls in the same calendar month.

---

## What I'd Do With More Time

1. **Wire up XBRL XML parsing:** `stages/extract.py` already includes `parse_xbrl_metadata()`, which could be connected to exchange XBRL attachments for deterministic quarter/date metadata.
2. **Lightweight OCR fallback:** Add an optional RapidOCR or Tesseract fallback when `ScannedPDFError` triggers so image-based filings aren't dropped.
3. **Bounded worker pool with rate limiting:** Replace sequential filing processing with an `asyncio.Semaphore` + token-bucket limiter tuned to Gemini RPM/TPM quotas.
4. **Cross-quarter tone & metric deltas:** Compare `guidance`, `risks`, and `key_metrics` against the prior quarter's stored JSON in SQLite to highlight changes automatically.
5. **Automated `pytest` suite:** Add unit and integration tests using recorded BSE/NSE JSON payloads and mock Gemini responses.
