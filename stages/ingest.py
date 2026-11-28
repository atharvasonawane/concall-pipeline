from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

import config
import storage

logger = logging.getLogger(__name__)

_CHROME_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

_BSE_ENDPOINT = "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
_BSE_ATTACH_LIVE = "https://www.bseindia.com/xml-data/corpfiling/AttachLive/"
_BSE_ATTACH_HIS = "https://www.bseindia.com/xml-data/corpfiling/AttachHis/"

_NSE_HOME_URL = "https://www.nseindia.com"
_NSE_ENDPOINT = "https://www.nseindia.com/api/corporate-announcements"

_BSE_HEADERS = {
    "User-Agent": _CHROME_USER_AGENT,
    "Referer": "https://www.bseindia.com/",
    "Origin": "https://www.bseindia.com",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
}

_NSE_HEADERS = {
    "User-Agent": _CHROME_USER_AGENT,
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}

_REJECT_WITHOUT_TRANSCRIPT = (
    "audio recording",
    "video recording",
    "schedule of",
    "intimation of analyst",
    "investor presentation",
    "press release",
    "postal ballot",
    "agm",
)

_FUTURE_TRANSCRIPT_PHRASES = (
    "transcript will be",
    "transcript shall be",
    "transcript in due course",
)

_DATE_FORMATS = (
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d",
    "%d-%b-%Y %H:%M:%S",
    "%d-%b-%Y %H:%M",
    "%d-%b-%Y",
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y",
    "%d-%m-%Y %H:%M:%S",
    "%d-%m-%Y",
    "%d %b %Y",
)


class _RetryableHTTPError(Exception):
    """Raised for HTTP 429 or 5xx responses that should be retried."""


@dataclass(frozen=True)
class FilingCandidate:
    company: str
    nse_symbol: str
    scrip_code: str
    source: str
    title: str
    description: str
    filing_date: str
    filing_date_bucket: str
    pdf_url: str
    fallback_pdf_url: str | None = None


def _extract_company_fields(company: dict[str, Any] | config.Company) -> tuple[str, str, str]:
    """Extract (company_name, nse_symbol, scrip_code) from a dict or config.Company."""
    if isinstance(company, config.Company):
        return company.name, company.nse_symbol, company.bse_code
    name = str(company.get("name") or company.get("company") or "")
    nse_symbol = str(company.get("nse_symbol") or "")
    scrip_code = str(company.get("bse_code") or company.get("scrip_code") or "")
    return name, nse_symbol, scrip_code


def _parse_filing_date(raw_dt: str | None) -> tuple[str, str]:
    """Parse an exchange timestamp into (YYYY-MM-DD, YYYY-MM)."""
    text = (raw_dt or "").strip()
    if text:
        cleaned = text.split("+")[0].rstrip("Z").strip()
        for fmt in _DATE_FORMATS:
            try:
                dt = datetime.strptime(cleaned, fmt)
                return dt.strftime("%Y-%m-%d"), dt.strftime("%Y-%m")
            except ValueError:
                continue
        match = re.search(r"(\d{4})-(\d{2})-(\d{2})", text)
        if match:
            ymd = f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
            return ymd, f"{match.group(1)}-{match.group(2)}"

    today = datetime.now(timezone.utc)
    return today.strftime("%Y-%m-%d"), today.strftime("%Y-%m")


def _sanitize_filename(pdf_url: str) -> str:
    """Extract a safe filename stem from a PDF URL."""
    path_name = Path(urlparse(pdf_url).path).stem
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", path_name).strip("_")
    return cleaned[:80] or "transcript"


def is_concall_transcript(title: str, description: str, pdf_url: str) -> bool:
    """Return True only when the filing is an actual concall transcript PDF."""
    url_path = urlparse(pdf_url.strip()).path.lower()
    if not url_path or not url_path.endswith(".pdf"):
        return False

    title_lower = title.lower()
    combined = f"{title} {description}".lower()

    if "transcript" not in combined:
        return False

    # Reject audio/video or schedule intimations that merely state a transcript will come later.
    if any(phrase in combined for phrase in _FUTURE_TRANSCRIPT_PHRASES) and "transcript" not in title_lower:
        return False

    if any(phrase in title_lower for phrase in _REJECT_WITHOUT_TRANSCRIPT) and "transcript" not in title_lower:
        return False

    return True


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type((httpx.TimeoutException, httpx.TransportError, _RetryableHTTPError)),
    reraise=True,
)
def _bse_get_json(client: httpx.Client, params: dict[str, Any]) -> dict[str, Any]:
    """Perform a retried GET request against the BSE announcements endpoint."""
    response = client.get(_BSE_ENDPOINT, params=params, headers=_BSE_HEADERS)
    if response.status_code == 429 or response.status_code >= 500:
        raise _RetryableHTTPError(f"BSE HTTP {response.status_code}")
    response.raise_for_status()
    payload = response.json()
    return payload if isinstance(payload, dict) else {}


def fetch_bse_filings(
    company: dict[str, Any] | config.Company,
    lookback_days: int = 120,
) -> list[FilingCandidate]:
    """Fetch and filter concall transcript candidates from BSE corporate announcements."""
    company_name, nse_symbol, scrip_code = _extract_company_fields(company)
    now = datetime.now(timezone.utc)
    from_dt = now - timedelta(days=lookback_days)
    params = {
        "pageno": 1,
        "strCat": -1,
        "strPrevDate": from_dt.strftime("%Y%m%d"),
        "strToDate": now.strftime("%Y%m%d"),
        "strSearch": "P",
        "strType": "C",
        "strScrip": scrip_code,
    }

    try:
        with httpx.Client(follow_redirects=True, timeout=20.0) as client:
            data = _bse_get_json(client, params)
    except Exception as exc:
        logger.warning("BSE fetch failed for %s (%s): %s", nse_symbol, scrip_code, exc)
        return []

    rows = data.get("Table") or []
    if not isinstance(rows, list):
        return []

    candidates: list[FilingCandidate] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        attachment = str(row.get("ATTACHMENTNAME") or "").strip()
        if not attachment:
            continue

        title = str(row.get("HEADLINE") or row.get("NEWSSUB") or "").strip()
        sub = str(row.get("NEWSSUB") or "").strip()
        subcat = str(row.get("SUBCATNAME") or "").strip()
        description = " ".join(part for part in (sub, subcat) if part).strip()

        if attachment.lower().startswith("http"):
            pdf_url = attachment
            fallback_url = None
        else:
            pdf_url = f"{_BSE_ATTACH_LIVE}{attachment}"
            fallback_url = f"{_BSE_ATTACH_HIS}{attachment}"

        if not is_concall_transcript(title, description, pdf_url):
            continue

        filing_date, filing_bucket = _parse_filing_date(
            str(row.get("NEWS_DT") or row.get("DT_TM") or "")
        )
        candidates.append(
            FilingCandidate(
                company=company_name,
                nse_symbol=nse_symbol,
                scrip_code=scrip_code,
                source="BSE",
                title=title or sub or "BSE Transcript",
                description=description,
                filing_date=filing_date,
                filing_date_bucket=filing_bucket,
                pdf_url=pdf_url,
                fallback_pdf_url=fallback_url,
            )
        )

    return candidates


def _create_nse_client() -> httpx.Client:
    """Create an httpx.Client warmed up with NSE session cookies."""
    client = httpx.Client(follow_redirects=True, timeout=20.0, headers=_NSE_HEADERS)
    try:
        client.get(
            _NSE_HOME_URL,
            headers={
                "User-Agent": _CHROME_USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
    except Exception as exc:
        logger.warning("NSE cookie warm-up failed: %s", exc)
    return client


def fetch_nse_filings(
    company: dict[str, Any] | config.Company,
    lookback_days: int = 120,
    client: httpx.Client | None = None,
) -> list[FilingCandidate]:
    """Fetch and filter concall transcript candidates from NSE corporate announcements."""
    company_name, nse_symbol, scrip_code = _extract_company_fields(company)
    now = datetime.now(timezone.utc)
    from_dt = now - timedelta(days=lookback_days)
    params = {
        "index": "equities",
        "symbol": nse_symbol,
        "from_date": from_dt.strftime("%d-%m-%Y"),
        "to_date": now.strftime("%d-%m-%Y"),
    }

    owns_client = client is None
    active_client = client if client is not None else _create_nse_client()
    try:
        response = active_client.get(_NSE_ENDPOINT, params=params, headers=_NSE_HEADERS)
        if response.status_code in (401, 403, 429):
            logger.warning("NSE returned HTTP %s for %s; skipping", response.status_code, nse_symbol)
            return []
        response.raise_for_status()
        payload = response.json()
    except (httpx.TimeoutException, httpx.HTTPError, ValueError) as exc:
        logger.warning("NSE fetch failed for %s: %s", nse_symbol, exc)
        return []
    finally:
        if owns_client:
            active_client.close()

    if not isinstance(payload, list):
        return []

    candidates: list[FilingCandidate] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        attachment = str(item.get("attchmntFile") or "").strip()
        if not attachment:
            continue

        if attachment.lower().startswith("http"):
            pdf_url = attachment
        else:
            pdf_url = f"https://nsearchives.nseindia.com/{attachment.lstrip('/')}"

        title = str(item.get("desc") or "").strip()
        description = str(item.get("attchmntText") or "").strip()
        if not is_concall_transcript(title, description, pdf_url):
            continue

        filing_date, filing_bucket = _parse_filing_date(
            str(item.get("sort_date") or item.get("an_dt") or "")
        )
        candidates.append(
            FilingCandidate(
                company=company_name,
                nse_symbol=nse_symbol,
                scrip_code=scrip_code,
                source="NSE",
                title=title or "NSE Transcript",
                description=description,
                filing_date=filing_date,
                filing_date_bucket=filing_bucket,
                pdf_url=pdf_url,
                fallback_pdf_url=None,
            )
        )

    return candidates


def download_pdf(
    pdf_url: str,
    dest_path: Path,
    fallback_url: str | None = None,
    source: str = "",
) -> Path | None:
    """Download a PDF file (trying fallback_url on 404) and verify %PDF magic bytes."""
    headers = _NSE_HEADERS if source.upper() == "NSE" else _BSE_HEADERS
    urls = [pdf_url] + ([fallback_url] if fallback_url else [])

    try:
        with httpx.Client(follow_redirects=True, timeout=30.0, headers=headers) as client:
            for idx, url in enumerate(urls):
                try:
                    response = client.get(url)
                except httpx.HTTPError as exc:
                    logger.warning("PDF request failed (%s): %s", url, exc)
                    continue

                if response.status_code == 404 and idx == 0 and fallback_url:
                    logger.info("Primary PDF 404 (%s); trying fallback %s", url, fallback_url)
                    continue

                if response.status_code != 200:
                    logger.warning("PDF download HTTP %s for %s", response.status_code, url)
                    continue

                content = response.content
                if not content.startswith(b"%PDF"):
                    logger.warning("Downloaded content is not a valid PDF (%s)", url)
                    continue

                dest_path.parent.mkdir(parents=True, exist_ok=True)
                dest_path.write_bytes(content)
                return dest_path
    except Exception as exc:
        logger.warning("Unexpected download error for %s: %s", pdf_url, exc)

    return None


def poll_all_companies(
    lookback_days: int = 120,
    max_per_company: int = 1,
) -> list[dict[str, Any]]:
    """Poll BSE & NSE for all configured companies, download new transcripts, and record them."""
    storage.init_db()
    downloaded_records: list[dict[str, Any]] = []

    nse_client = _create_nse_client()
    try:
        for idx, company in enumerate(config.TARGET_COMPANIES):
            if idx > 0:
                time.sleep(1.2)

            bse_candidates = fetch_bse_filings(company, lookback_days=lookback_days)
            time.sleep(1.2)
            nse_candidates = fetch_nse_filings(
                company,
                lookback_days=lookback_days,
                client=nse_client,
            )

            logger.info(
                "[%s] Candidates found: BSE=%d, NSE=%d",
                company.nse_symbol,
                len(bse_candidates),
                len(nse_candidates),
            )

            combined = sorted(
                bse_candidates + nse_candidates,
                key=lambda c: c.filing_date,
                reverse=True,
            )

            target_buckets: list[str] = []
            for candidate in combined:
                if candidate.filing_date_bucket not in target_buckets:
                    target_buckets.append(candidate.filing_date_bucket)
                if len(target_buckets) >= max_per_company:
                    break

            company_downloads = 0
            for candidate in combined:
                if candidate.filing_date_bucket not in target_buckets:
                    continue
                if company_downloads >= max_per_company:
                    break

                if storage.is_duplicate_filing(
                    candidate.nse_symbol,
                    candidate.filing_date_bucket,
                    source_url=candidate.pdf_url,
                ):
                    continue

                safe_name = _sanitize_filename(candidate.pdf_url)
                dest_path = (
                    config.DATA_DIR
                    / "raw"
                    / candidate.nse_symbol
                    / f"{candidate.source}_{candidate.filing_date}_{safe_name}.pdf"
                )

                saved_path = download_pdf(
                    candidate.pdf_url,
                    dest_path,
                    fallback_url=candidate.fallback_pdf_url,
                    source=candidate.source,
                )
                if saved_path is None:
                    continue

                sha256 = storage.compute_sha256(saved_path)
                if storage.is_duplicate_filing(
                    candidate.nse_symbol,
                    candidate.filing_date_bucket,
                    pdf_sha256=sha256,
                ):
                    saved_path.unlink(missing_ok=True)
                    continue

                filing_id = storage.record_filing(
                    nse_symbol=candidate.nse_symbol,
                    scrip_code=candidate.scrip_code,
                    source=candidate.source,
                    filing_date_bucket=candidate.filing_date_bucket,
                    source_url=candidate.pdf_url,
                    title=candidate.title,
                    pdf_sha256=sha256,
                    pdf_path=str(saved_path),
                    status="pending",
                )
                downloaded_records.append(
                    {
                        "filing_id": filing_id,
                        "company": candidate.company,
                        "nse_symbol": candidate.nse_symbol,
                        "scrip_code": candidate.scrip_code,
                        "source": candidate.source,
                        "source_url": candidate.pdf_url,
                        "filing_date": candidate.filing_date,
                        "pdf_path": str(saved_path),
                    }
                )
                company_downloads += 1
    finally:
        nse_client.close()

    return downloaded_records


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    storage.init_db()

    print("=== First Poll (lookback_days=120, max_per_company=1) ===")
    first_run = poll_all_companies(lookback_days=120, max_per_company=1)
    print(f"Newly downloaded PDFs: {len(first_run)}")
    for item in first_run:
        size_kb = Path(item["pdf_path"]).stat().st_size / 1024.0
        print(
            f"  - [{item['nse_symbol']}] {item['source']} {item['filing_date']} "
            f"-> {item['pdf_path']} ({size_kb:.1f} KB)"
        )

    print("\n=== Second Poll (dedup verification) ===")
    second_run = poll_all_companies(lookback_days=120, max_per_company=1)
    print(f"Newly downloaded PDFs on second pass: {len(second_run)}")
