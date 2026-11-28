from __future__ import annotations

import math
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import fitz

_MIN_EXTRACTED_CHARS = 200
_REPEATED_LINE_PAGE_RATIO = 0.40
_MAX_HEADER_FOOTER_LEN = 120
_PARAGRAPH_GAP_THRESHOLD = 10.0

_PAGE_NUMBER_RE = re.compile(
    r"^(?:page\s+\d+(?:\s+of\s+\d+)?|-\s*\d+\s*-|\[\s*\d+\s*\]|\d{1,4})$",
    re.IGNORECASE,
)
_SPEAKER_LABEL_RE = re.compile(
    r"^[A-Za-z][A-Za-z0-9\s.\-',&/()]{0,60}:$"
)
_SPEAKER_PREFIX_RE = re.compile(
    r"^[A-Za-z][A-Za-z0-9\s.\-',&/()]{0,60}:\s+\S"
)

_XBRL_TAG_MAP: dict[str, str] = {
    "company": "company",
    "companyname": "company",
    "nameofcompany": "company",
    "scrip_code": "scrip_code",
    "scripcode": "scrip_code",
    "bsecode": "scrip_code",
    "event_date": "event_date",
    "eventdate": "event_date",
    "dateofevent": "event_date",
    "calldate": "event_date",
    "quarter": "quarter",
    "financialquarter": "quarter",
}


class ScannedPDFError(Exception):
    """Raised when a PDF yields too little extractable text (likely scanned)."""


@dataclass
class ExtractedTranscript:
    text: str
    page_count: int
    char_count: int
    word_count: int
    metadata: dict[str, str] = field(default_factory=dict)


def _is_speaker_line(line: str) -> bool:
    return bool(_SPEAKER_LABEL_RE.match(line) or _SPEAKER_PREFIX_RE.match(line))


def _is_page_number(line: str) -> bool:
    return bool(_PAGE_NUMBER_RE.match(line))


def _extract_page_blocks(page: fitz.Page) -> list[tuple[float, float, list[str]]]:
    """Return sorted (y0, y1, lines) text blocks for a single PDF page."""
    raw_blocks = page.get_text("blocks", sort=True)
    result: list[tuple[float, float, list[str]]] = []
    for block in raw_blocks:
        # block tuple: (x0, y0, x1, y1, text, block_no, block_type)
        if len(block) < 7 or block[6] != 0:
            continue
        lines = [ln.strip() for ln in str(block[4]).splitlines() if ln.strip()]
        if lines:
            result.append((float(block[1]), float(block[3]), lines))
    return result


def _find_repeated_headers_footers(
    pages_blocks: list[list[tuple[float, float, list[str]]]],
) -> set[str]:
    """Identify short non-speaker lines appearing identically on >= 40% of pages."""
    page_count = len(pages_blocks)
    if page_count < 2:
        return set()

    line_page_counts: Counter[str] = Counter()
    for blocks in pages_blocks:
        unique_lines = {
            line
            for _, _, lines in blocks
            for line in lines
            if len(line) <= _MAX_HEADER_FOOTER_LEN
            and not _SPEAKER_LABEL_RE.match(line)
            and any(ch.isalnum() for ch in line)
        }
        line_page_counts.update(unique_lines)

    min_pages = max(2, math.ceil(_REPEATED_LINE_PAGE_RATIO * page_count))
    return {line for line, count in line_page_counts.items() if count >= min_pages}


def _clean_pages_text(
    pages_blocks: list[list[tuple[float, float, list[str]]]],
) -> str:
    """Strip headers/footers/page numbers and normalize whitespace across pages."""
    repeated = _find_repeated_headers_footers(pages_blocks)
    page_texts: list[str] = []

    for blocks in pages_blocks:
        chunks: list[str] = []
        prev_y1: float | None = None

        for y0, y1, lines in blocks:
            kept = [
                line
                for line in lines
                if line not in repeated and not _is_page_number(line)
            ]
            if not kept:
                continue

            block_text = "\n".join(kept)
            if chunks:
                gap = y0 - prev_y1 if prev_y1 is not None else 0.0
                if gap > _PARAGRAPH_GAP_THRESHOLD or _is_speaker_line(kept[0]):
                    chunks.append("\n\n" + block_text)
                else:
                    chunks.append("\n" + block_text)
            else:
                chunks.append(block_text)

            prev_y1 = y1

        page_text = "".join(chunks).strip()
        if page_text:
            page_texts.append(page_text)

    combined = "\n\n".join(page_texts)
    combined = re.sub(r"[ \t]+\n", "\n", combined)
    combined = re.sub(r"\n{3,}", "\n\n", combined)
    return combined.strip()


def extract_pdf_text(pdf_path: str | Path) -> ExtractedTranscript:
    """Extract cleaned reading-order text and metadata from a transcript PDF."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    with fitz.open(path) as doc:
        page_count = len(doc)
        metadata = {
            str(k): str(v).strip()
            for k, v in (doc.metadata or {}).items()
            if v is not None and str(v).strip()
        }
        pages_blocks = [_extract_page_blocks(page) for page in doc]

    cleaned_text = _clean_pages_text(pages_blocks)
    char_count = len(cleaned_text)
    if char_count < _MIN_EXTRACTED_CHARS:
        raise ScannedPDFError(
            f"Extracted text is only {char_count} characters "
            f"(< {_MIN_EXTRACTED_CHARS}); PDF may be scanned: {path}"
        )

    word_count = len(cleaned_text.split())
    return ExtractedTranscript(
        text=cleaned_text,
        page_count=page_count,
        char_count=char_count,
        word_count=word_count,
        metadata=metadata,
    )


def parse_xbrl_metadata(xml_path: str | Path) -> dict[str, str]:
    """Safely extract company, scrip_code, event_date, and quarter from XBRL XML."""
    path = Path(xml_path)
    if not path.is_file():
        return {}

    try:
        tree = ET.parse(path)
    except (ET.ParseError, OSError):
        return {}

    root = tree.getroot()
    extracted: dict[str, str] = {}

    for elem in root.iter():
        if not isinstance(elem.tag, str):
            continue
        local_name = elem.tag.split("}", 1)[-1].strip().lower()
        target_key = _XBRL_TAG_MAP.get(local_name)
        if not target_key:
            continue
        value = (elem.text or "").strip()
        if not value:
            continue
        # Prefer exact canonical tag names over aliases if both exist.
        if target_key not in extracted or local_name == target_key:
            extracted[target_key] = value

    return extracted


if __name__ == "__main__":
    target_pdf = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/sample.pdf")
    result = extract_pdf_text(target_pdf)
    print(
        f"Pages: {result.page_count} | "
        f"Words: {result.word_count} | "
        f"Chars: {result.char_count}"
    )
    print("\n--- First 500 chars ---")
    print(result.text[:500])
    print("\n--- Last 300 chars ---")
    print(result.text[-300:])
