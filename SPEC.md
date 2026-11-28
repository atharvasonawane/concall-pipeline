# SPEC.md — NSE/BSE Concall Transcript Pipeline

## Core Goal
Unattended real-time Python pipeline for 6 NSE/BSE companies (**Watch & Ingest -> Extract -> AI Summarize -> Serve & Stream** via minimal UI + WebSocket), launched with `python main.py`.

## Functional Requirements

### FR-1: Watch & Ingest (`stages/ingest.py`)
- Poll BSE (`api.bseindia.com`) and NSE (`nseindia.com`) corporate announcements with realistic browser headers, NSE cookie warm-up, 1-2s polite delays, and `tenacity` retries.
- Filter for actual concall transcript PDFs (exclude audio-only/unrelated filings).
- Download PDFs to `data/raw/{nse_symbol}/`.
- Deduplicate across exchanges in SQLite using `(nse_symbol, filing_date_bucket)` and PDF SHA-256.

### FR-2: Extract (`stages/extract.py`)
- Extract reading-order text via PyMuPDF (`fitz`).
- Strip repeated headers/footers and page numbers.
- Preserve speaker labels.
- Optionally parse XBRL XML metadata.
- Raise `ScannedPDFError` if extracted text < 200 chars.

### FR-3: AI Summarize (`stages/summarize.py`)
- Handle 15-40+ page transcripts via overlapping chunks (~6,000-8,000 words) and Map-Reduce (`MAP_MODEL` for chunks, `REDUCE_MODEL` for final merge).
- Strict zero-hallucination grounding (`[]` or `null` if not in transcript).
- Output validated JSON (`company`, `scrip_code`, `nse_symbol`, `quarter`, `call_date`, `source`, `source_url`, `tldr`, `management_commentary`, `guidance`, `segment_performance`, `key_metrics`, `notable_qa`, `risks`) and deterministic Markdown to `data/summaries/`.

### FR-4: Storage (`storage.py`)
- Python stdlib `sqlite3` (`data/pipeline.db`) with `filings` and `summaries` tables.

### FR-5: Serve & Stream (`stages/serve.py`, `static/index.html`, `main.py`)
- FastAPI + `asyncio` background poller in `lifespan` (initial sweep + poll every `POLL_INTERVAL_SECONDS`).
- REST endpoints: `/`, `/api/summaries`, `/api/summaries/{id}`, `/api/health`.
- WebSocket `/ws` broadcasting new summaries live.
- Single-file `static/index.html` UI.
- Launched via `python main.py`.

## Non-Goals
- Docker, React, ORM, OCR, sentiment scoring, backfill.

## Implementation Slices
1. **Phase 0**: Setup
2. **Slice 1**: Extract + Summarize
3. **Slice 2**: Storage + Ingest
4. **Slice 3**: Serve + WebSocket + UI + `main.py`
5. **Slice 4**: 3+ company samples + README + GitHub
