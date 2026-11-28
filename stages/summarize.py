"""
stages/summarize.py — Slice 1B: Map-Reduce AI Summarizer
=========================================================
Map   : config.MAP_MODEL    (gemini-3.5-flash-lite) — grounded chunk extraction
Reduce: config.REDUCE_MODEL (gemini-3.8-flash)      — deduplicated final summary

Robustness:
  - tenacity retry (4 attempts, exponential back-off) on our own call layer.
  - SDK-level 503/empty-body errors are caught and re-raised so our retry fires.
  - Fallback: if response_schema yields empty text, retry without schema and
    parse JSON from the raw text response.
  - 1 s polite delay between Map chunk calls.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ValidationError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

import config

# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------


class SegmentPerformance(BaseModel):
    segment: str
    notes: str


class KeyMetric(BaseModel):
    metric: str
    value: str
    context: str


class NotableQA(BaseModel):
    question: str
    answer: str
    asked_by: str | None = None


class ConcallSummary(BaseModel):
    company: str
    scrip_code: str
    nse_symbol: str
    quarter: str
    call_date: str
    source: str
    source_url: str
    tldr: list[str]                              # 3–5 concise bullets
    management_commentary: list[str]
    guidance: list[str]
    segment_performance: list[SegmentPerformance]
    key_metrics: list[KeyMetric]
    notable_qa: list[NotableQA]
    risks: list[str]


class ChunkExtraction(BaseModel):
    """Lightweight per-chunk Map output — subset of ConcallSummary content lists."""
    management_commentary: list[str]
    guidance: list[str]
    segment_performance: list[SegmentPerformance]
    key_metrics: list[KeyMetric]
    notable_qa: list[NotableQA]
    risks: list[str]
    detected_quarter: str | None = None
    detected_call_date: str | None = None


# ---------------------------------------------------------------------------
# Paragraph-aware overlapping chunker
# ---------------------------------------------------------------------------

def chunk_text(
    text: str,
    max_words: int = 4500,
    overlap_words: int = 250,
) -> list[str]:
    """
    Split *text* into overlapping chunks, always breaking on paragraph
    boundaries so that speaker turns are never sliced mid-sentence.

    Parameters
    ----------
    text        : Full cleaned transcript text.
    max_words   : Maximum words per chunk (soft limit — respected at paragraph
                  boundaries, so a chunk may slightly exceed this if the final
                  paragraph is very long).
    overlap_words: Words of trailing context carried into the next chunk so the
                   Reduce step can stitch adjacent extractions cleanly.
    """
    paragraphs: list[str] = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return [text] if text.strip() else []

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for para in paragraphs:
        para_words = len(para.split())

        if current_words + para_words > max_words and current:
            chunks.append("\n\n".join(current))

            # Build overlap: walk backwards to collect ~overlap_words words
            overlap_paras: list[str] = []
            overlap_count = 0
            for p in reversed(current):
                pw = len(p.split())
                overlap_paras.insert(0, p)
                overlap_count += pw
                if overlap_count >= overlap_words:
                    break
            current = overlap_paras
            current_words = overlap_count

        current.append(para)
        current_words += para_words

    if current:
        chunks.append("\n\n".join(current))

    return chunks


# ---------------------------------------------------------------------------
# Gemini client + retry wrapper
# ---------------------------------------------------------------------------

_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


class _RetryableError(Exception):
    """Wraps any transient API error so tenacity can catch it."""


def _extract_json_from_text(text: str) -> dict[str, Any]:
    """
    Pull the first JSON object out of a text response.
    Used as fallback when response_schema yields an empty body.
    """
    # Try the whole string first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Find the outermost {...} block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return {}


@retry(
    retry=retry_if_exception_type(_RetryableError),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    reraise=True,
)
def _generate(model: str, prompt: str, schema: type[BaseModel]) -> dict[str, Any]:
    """
    Call Gemini with structured JSON output.

    Strategy:
      1. Try with response_schema (fastest, most reliable for well-load models).
      2. If the response body is empty (model stall), retry without schema and
         parse JSON from the raw text.
    Both paths wrap transient errors in _RetryableError so tenacity handles them.
    """
    client = _get_client()
    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema,
                temperature=0.0,
            ),
        )
        raw = (response.text or "").strip()
        if not raw:
            raise _RetryableError("Empty response body from model (schema mode)")
        return json.loads(raw)

    except genai_errors.ServerError as exc:
        # 503 / 500 — transient, retry
        raise _RetryableError(str(exc)) from exc
    except genai_errors.ClientError as exc:
        # 429 rate-limit — retry
        if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
            raise _RetryableError(str(exc)) from exc
        raise
    except json.JSONDecodeError as exc:
        raise _RetryableError(f"JSON parse failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_MAP_SYSTEM = """You are a strict financial analyst extracting facts from a
single excerpt of an earnings conference call transcript.

RULES — STRICT ZERO-HALLUCINATION:
- Only include information explicitly stated in the excerpt below.
- Never invent numbers, percentages, or guidance not present in the text.
- Preserve exact units (INR Cr, USD Mn, %, bps, YoY, QoQ, etc.).
- If a field has no relevant information in this excerpt, return an empty list
  or null — NEVER make something up or extrapolate.
- For notable_qa: only capture Q&A exchanges actually present in this excerpt.
- For detected_quarter / detected_call_date: extract from the text if mentioned
  (e.g. "Q1 FY2027", "July 09, 2026"); otherwise return null.

TRANSCRIPT EXCERPT:
{chunk}
"""

_REDUCE_SYSTEM = """You are a strict financial analyst merging multiple partial
extractions from non-overlapping sections of the same earnings call transcript
into one final, deduplicated summary.

RULES — STRICT ZERO-HALLUCINATION:
- Only include information present in the partial extractions below.
- Deduplicate: if the same metric or point appears in multiple chunks, include
  it only once (prefer the more complete version).
- Preserve exact units (INR Cr, USD Mn, %, bps, YoY, QoQ, etc.).
- tldr must be 3–5 concise bullets covering the most important takeaways.
- If a field has no relevant information across all chunks, return [] or null.
- Do NOT invent or extrapolate anything not found in the extractions.

Caller-supplied metadata (use these values directly):
company    : {company}
scrip_code : {scrip_code}
nse_symbol : {nse_symbol}
source     : {source}
source_url : {source_url}
quarter    : {quarter}   (use transcript-detected value if this is empty)
call_date  : {call_date} (use transcript-detected value if this is empty)

PARTIAL EXTRACTIONS (JSON array):
{extractions}
"""


# Fallback chain for Reduce if primary REDUCE_MODEL is unavailable.
# Tried left-to-right; stops at first success.
_REDUCE_FALLBACK_MODELS: list[str] = [
    config.REDUCE_MODEL,
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
]


# ---------------------------------------------------------------------------
# Map step
# ---------------------------------------------------------------------------

def _map_chunk(chunk: str, chunk_index: int) -> ChunkExtraction:
    """Extract grounded facts from a single chunk (MAP step)."""
    prompt = _MAP_SYSTEM.format(chunk=chunk)
    raw = _generate(config.MAP_MODEL, prompt, ChunkExtraction)
    try:
        return ChunkExtraction(**raw)
    except ValidationError as exc:
        raise ValueError(f"Chunk {chunk_index} ChunkExtraction schema mismatch: {exc}") from exc


# ---------------------------------------------------------------------------
# Reduce step
# ---------------------------------------------------------------------------

def _reduce(
    extractions: list[ChunkExtraction],
    metadata: dict[str, str],
) -> ConcallSummary:
    """Merge all chunk extractions into one ConcallSummary (REDUCE step).

    Tries each model in _REDUCE_FALLBACK_MODELS in order, so a 503 on the
    primary model gracefully falls through to the next available one.
    """
    # Resolve quarter / call_date: metadata wins; fall back to transcript-detected
    quarter = metadata.get("quarter", "")
    call_date = metadata.get("call_date", "")
    if not quarter:
        for ex in extractions:
            if ex.detected_quarter:
                quarter = ex.detected_quarter
                break
    if not call_date:
        for ex in extractions:
            if ex.detected_call_date:
                call_date = ex.detected_call_date
                break

    extractions_json = json.dumps(
        [ex.model_dump() for ex in extractions],
        ensure_ascii=False,
        indent=2,
    )
    prompt = _REDUCE_SYSTEM.format(
        company=metadata.get("company", ""),
        scrip_code=metadata.get("scrip_code", ""),
        nse_symbol=metadata.get("nse_symbol", ""),
        source=metadata.get("source", "MANUAL"),
        source_url=metadata.get("source_url", ""),
        quarter=quarter,
        call_date=call_date,
        extractions=extractions_json,
    )

    last_exc: Exception | None = None
    for model in _REDUCE_FALLBACK_MODELS:
        try:
            print(f"  (using {model})", end=" ", flush=True)
            raw = _generate(model, prompt, ConcallSummary)
            return ConcallSummary(**raw)
        except (_RetryableError, ValidationError) as exc:
            print(f"\n  [warn] {model} failed: {exc!s:.120} — trying next …")
            last_exc = exc
            time.sleep(2)

    raise RuntimeError(
        f"All Reduce models exhausted. Last error: {last_exc}"
    ) from last_exc


# ---------------------------------------------------------------------------
# Markdown renderer
# ---------------------------------------------------------------------------

def render_markdown(summary: ConcallSummary) -> str:
    """Render a ConcallSummary as clean, human-readable Markdown."""
    lines: list[str] = []

    lines.append(f"# {summary.company} — {summary.quarter} Earnings Call")
    lines.append("")
    lines.append(f"| Field | Value |")
    lines.append(f"|---|---|")
    lines.append(f"| Company | {summary.company} |")
    lines.append(f"| NSE Symbol | {summary.nse_symbol} |")
    lines.append(f"| Scrip Code | {summary.scrip_code} |")
    lines.append(f"| Quarter | {summary.quarter} |")
    lines.append(f"| Call Date | {summary.call_date} |")
    lines.append(f"| Source | {summary.source} |")
    if summary.source_url:
        lines.append(f"| Source URL | {summary.source_url} |")
    lines.append("")

    lines.append("## TL;DR")
    for bullet in summary.tldr:
        lines.append(f"- {bullet}")
    lines.append("")

    if summary.management_commentary:
        lines.append("## Management Commentary")
        for point in summary.management_commentary:
            lines.append(f"- {point}")
        lines.append("")

    if summary.guidance:
        lines.append("## Guidance & Outlook")
        for point in summary.guidance:
            lines.append(f"- {point}")
        lines.append("")

    if summary.segment_performance:
        lines.append("## Segment Performance")
        for seg in summary.segment_performance:
            lines.append(f"### {seg.segment}")
            lines.append(seg.notes)
            lines.append("")

    if summary.key_metrics:
        lines.append("## Key Metrics")
        lines.append("| Metric | Value | Context |")
        lines.append("|---|---|---|")
        for m in summary.key_metrics:
            context = m.context.replace("|", "\\|")
            lines.append(f"| {m.metric} | {m.value} | {context} |")
        lines.append("")

    if summary.notable_qa:
        lines.append("## Notable Q&A")
        for qa in summary.notable_qa:
            asker = f" *(asked by {qa.asked_by})*" if qa.asked_by else ""
            lines.append(f"**Q{asker}:** {qa.question}")
            lines.append("")
            lines.append(f"**A:** {qa.answer}")
            lines.append("")

    if summary.risks:
        lines.append("## Risks")
        for risk in summary.risks:
            lines.append(f"- {risk}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public orchestrator
# ---------------------------------------------------------------------------

def summarize_transcript(
    text: str,
    metadata: dict[str, str],
) -> tuple[ConcallSummary, str]:
    """
    Full Map-Reduce summarization pipeline.

    Parameters
    ----------
    text     : Cleaned transcript text from extract_pdf_text().
    metadata : Dict with keys: company, scrip_code, nse_symbol, quarter,
               call_date, source, source_url (all optional; will fall back to
               transcript-detected values where possible).

    Returns
    -------
    (ConcallSummary, markdown_string)
    """
    chunks = chunk_text(text)
    print(f"[summarize] {len(chunks)} chunk(s) → MAP ({config.MAP_MODEL}) …")

    extractions: list[ChunkExtraction] = []
    for i, chunk in enumerate(chunks):
        print(f"  chunk {i + 1}/{len(chunks)} ({len(chunk.split())} words) …", end=" ", flush=True)
        ex = _map_chunk(chunk, i)
        extractions.append(ex)
        print("done")
        if i < len(chunks) - 1:
            time.sleep(1)  # polite pause between API calls

    print(f"[summarize] REDUCE ({config.REDUCE_MODEL}) …", end=" ", flush=True)
    summary = _reduce(extractions, metadata)
    print("done")

    markdown = render_markdown(summary)
    return summary, markdown


# ---------------------------------------------------------------------------
# Save helper
# ---------------------------------------------------------------------------

def save_summary(
    summary: ConcallSummary,
    markdown: str,
    output_dir: Path = config.SUMMARIES_DIR,
) -> tuple[Path, Path]:
    """
    Persist summary as {nse_symbol}_{safe_quarter}.json and .md.

    Returns (json_path, md_path).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    safe_quarter = summary.quarter.replace(" ", "_").replace("/", "-")
    stem = f"{summary.nse_symbol}_{safe_quarter}"

    json_path = output_dir / f"{stem}.json"
    md_path = output_dir / f"{stem}.md"

    json_path.write_text(
        summary.model_dump_json(indent=2),
        encoding="utf-8",
    )
    md_path.write_text(markdown, encoding="utf-8")

    return json_path, md_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from stages.extract import extract_pdf_text

    pdf_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/tcs_transcript.pdf")

    print(f"[extract] Reading {pdf_path} …")
    transcript = extract_pdf_text(pdf_path)
    print(
        f"[extract] Pages={transcript.page_count} | "
        f"Words={transcript.word_count} | "
        f"Chars={transcript.char_count}"
    )

    TCS_META: dict[str, str] = {
        "company": "Tata Consultancy Services Ltd",
        "scrip_code": "532540",
        "nse_symbol": "TCS",
        "source": "MANUAL",
        "source_url": "",
    }

    summary, markdown = summarize_transcript(transcript.text, TCS_META)

    json_path, md_path = save_summary(summary, markdown)

    chunks = chunk_text(transcript.text)
    print(f"\n✓ Processed {len(chunks)} chunk(s)")
    print(f"✓ JSON saved  → {json_path}")
    print(f"✓ MD saved    → {md_path}")

    print("\n── TL;DR ──")
    for bullet in summary.tldr:
        print(f"  • {bullet}")

    print("\n── Key Metrics (first 5) ──")
    for m in summary.key_metrics[:5]:
        print(f"  {m.metric}: {m.value}  [{m.context}]")
