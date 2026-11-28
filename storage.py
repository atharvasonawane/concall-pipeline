from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _connect(db_path: str | Path = config.DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection, commit/rollback on exit, and always close it."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db(db_path: str | Path = config.DB_PATH) -> None:
    """Initialize the SQLite database schema and enable WAL mode."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with _connect(path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS filings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nse_symbol TEXT NOT NULL,
                scrip_code TEXT NOT NULL,
                source TEXT NOT NULL,
                source_url TEXT,
                title TEXT,
                filing_date_bucket TEXT NOT NULL,
                pdf_sha256 TEXT,
                pdf_path TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_filings_symbol_bucket
                ON filings (nse_symbol, filing_date_bucket);

            CREATE INDEX IF NOT EXISTS idx_filings_pdf_sha256
                ON filings (pdf_sha256);

            CREATE TABLE IF NOT EXISTS summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filing_id INTEGER REFERENCES filings(id),
                company TEXT NOT NULL,
                scrip_code TEXT NOT NULL,
                nse_symbol TEXT NOT NULL,
                quarter TEXT NOT NULL,
                call_date TEXT,
                source TEXT NOT NULL,
                source_url TEXT,
                json_payload TEXT NOT NULL,
                markdown_text TEXT NOT NULL,
                json_path TEXT,
                md_path TEXT,
                created_at TEXT NOT NULL
            );
            """
        )


def compute_sha256(file_path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_duplicate_filing(
    nse_symbol: str,
    filing_date_bucket: str,
    pdf_sha256: str | None = None,
    source_url: str | None = None,
    db_path: str | Path = config.DB_PATH,
) -> bool:
    """Check whether a filing already exists by SHA-256, source URL, or symbol+date bucket."""
    with _connect(db_path) as conn:
        if pdf_sha256:
            row = conn.execute(
                "SELECT 1 FROM filings WHERE pdf_sha256 = ? LIMIT 1",
                (pdf_sha256,),
            ).fetchone()
            if row is not None:
                return True

        if source_url:
            row = conn.execute(
                "SELECT 1 FROM filings WHERE source_url = ? LIMIT 1",
                (source_url,),
            ).fetchone()
            if row is not None:
                return True

        row = conn.execute(
            """
            SELECT 1 FROM filings
            WHERE nse_symbol = ?
              AND filing_date_bucket = ?
              AND status IN ('processed', 'pending')
            LIMIT 1
            """,
            (nse_symbol, filing_date_bucket),
        ).fetchone()
        return row is not None


def record_filing(
    nse_symbol: str,
    scrip_code: str,
    source: str,
    filing_date_bucket: str,
    source_url: str | None = None,
    title: str | None = None,
    pdf_sha256: str | None = None,
    pdf_path: str | None = None,
    status: str = "pending",
    error_message: str | None = None,
    db_path: str | Path = config.DB_PATH,
) -> int:
    """Insert a new filing record and return its filing_id."""
    now = _utc_now_iso()
    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO filings (
                nse_symbol, scrip_code, source, source_url, title,
                filing_date_bucket, pdf_sha256, pdf_path, status,
                error_message, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                nse_symbol,
                scrip_code,
                source,
                source_url,
                title,
                filing_date_bucket,
                pdf_sha256,
                pdf_path,
                status,
                error_message,
                now,
                now,
            ),
        )
        assert cursor.lastrowid is not None
        return int(cursor.lastrowid)


def update_filing_status(
    filing_id: int,
    status: str,
    pdf_sha256: str | None = None,
    pdf_path: str | None = None,
    error_message: str | None = None,
    db_path: str | Path = config.DB_PATH,
) -> None:
    """Update status and optional metadata fields for an existing filing."""
    fields = ["status = ?", "updated_at = ?"]
    params: list[Any] = [status, _utc_now_iso()]

    if pdf_sha256 is not None:
        fields.append("pdf_sha256 = ?")
        params.append(pdf_sha256)
    if pdf_path is not None:
        fields.append("pdf_path = ?")
        params.append(pdf_path)
    if error_message is not None:
        fields.append("error_message = ?")
        params.append(error_message)

    params.append(filing_id)
    query = f"UPDATE filings SET {', '.join(fields)} WHERE id = ?"
    with _connect(db_path) as conn:
        conn.execute(query, params)


def save_summary_record(
    filing_id: int | None,
    summary_dict: dict[str, Any],
    markdown_text: str,
    json_path: str = "",
    md_path: str = "",
    db_path: str | Path = config.DB_PATH,
) -> int:
    """Persist a summary record and return its summary_id."""
    now = _utc_now_iso()
    json_payload = json.dumps(summary_dict, ensure_ascii=False)
    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO summaries (
                filing_id, company, scrip_code, nse_symbol, quarter,
                call_date, source, source_url, json_payload,
                markdown_text, json_path, md_path, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                filing_id,
                str(summary_dict.get("company") or ""),
                str(summary_dict.get("scrip_code") or ""),
                str(summary_dict.get("nse_symbol") or ""),
                str(summary_dict.get("quarter") or ""),
                summary_dict.get("call_date"),
                str(summary_dict.get("source") or ""),
                summary_dict.get("source_url"),
                json_payload,
                markdown_text,
                json_path,
                md_path,
                now,
            ),
        )
        assert cursor.lastrowid is not None
        return int(cursor.lastrowid)


def _row_to_summary_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite summary row into an API-ready dictionary."""
    return {
        "id": row["id"],
        "filing_id": row["filing_id"],
        "company": row["company"],
        "scrip_code": row["scrip_code"],
        "nse_symbol": row["nse_symbol"],
        "quarter": row["quarter"],
        "call_date": row["call_date"],
        "source": row["source"],
        "source_url": row["source_url"],
        "data": json.loads(row["json_payload"]),
        "markdown_text": row["markdown_text"],
        "json_path": row["json_path"],
        "md_path": row["md_path"],
        "created_at": row["created_at"],
    }


def list_summaries(
    limit: int = 50,
    db_path: str | Path = config.DB_PATH,
) -> list[dict[str, Any]]:
    """Return summaries ordered newest-first with parsed JSON under key 'data'."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM summaries ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_summary_dict(row) for row in rows]


def get_summary_by_id(
    summary_id: int,
    db_path: str | Path = config.DB_PATH,
) -> dict[str, Any] | None:
    """Return a single summary by ID, or None if not found."""
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM summaries WHERE id = ?",
            (summary_id,),
        ).fetchone()
    return _row_to_summary_dict(row) if row is not None else None


def get_pending_filings(
    db_path: str | Path = config.DB_PATH,
) -> list[dict[str, Any]]:
    """Return all filings with status='pending' ordered oldest-first."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM filings WHERE status = 'pending' ORDER BY id ASC"
        ).fetchall()
    return [dict(row) for row in rows]


def get_pipeline_stats(db_path: str | Path = config.DB_PATH) -> dict[str, Any]:
    """Return filing counts grouped by status and total summaries count."""
    with _connect(db_path) as conn:
        status_rows = conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM filings GROUP BY status"
        ).fetchall()
        total_summaries_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM summaries"
        ).fetchone()

    filings_by_status = {row["status"]: int(row["cnt"]) for row in status_rows}
    return {
        "filings_by_status": filings_by_status,
        "total_filings": sum(filings_by_status.values()),
        "total_summaries": int(total_summaries_row["cnt"]) if total_summaries_row else 0,
    }


if __name__ == "__main__":
    test_db = config.DATA_DIR / "test_storage.db"

    def _cleanup_test_db() -> None:
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{test_db}{suffix}")
            if p.exists():
                p.unlink()

    _cleanup_test_db()
    try:
        init_db(test_db)

        filing_id = record_filing(
            nse_symbol="TCS",
            scrip_code="532540",
            source="NSE",
            filing_date_bucket="2026-10-15",
            source_url="https://example.com/tcs-q2.pdf",
            title="TCS Q2 Concall Transcript",
            pdf_sha256="abc123sha256",
            pdf_path="data/raw/TCS/tcs_q2.pdf",
            status="pending",
            db_path=test_db,
        )
        assert filing_id == 1

        # Duplicate detection by (nse_symbol, filing_date_bucket)
        assert is_duplicate_filing("TCS", "2026-10-15", db_path=test_db) is True
        # Duplicate detection by pdf_sha256 (even with different symbol/date)
        assert (
            is_duplicate_filing(
                "INFY", "2026-10-20", pdf_sha256="abc123sha256", db_path=test_db
            )
            is True
        )
        # Non-duplicate
        assert is_duplicate_filing("HDFCBANK", "2026-10-15", db_path=test_db) is False

        pending = get_pending_filings(db_path=test_db)
        assert len(pending) == 1
        assert pending[0]["id"] == filing_id

        update_filing_status(
            filing_id=filing_id,
            status="processed",
            db_path=test_db,
        )
        assert get_pending_filings(db_path=test_db) == []

        sample_summary = {
            "company": "Tata Consultancy Services Ltd",
            "scrip_code": "532540",
            "nse_symbol": "TCS",
            "quarter": "Q2 FY27",
            "call_date": "2026-10-15",
            "source": "NSE",
            "source_url": "https://example.com/tcs-q2.pdf",
            "tldr": ["Steady growth in BFSI."],
        }
        summary_id = save_summary_record(
            filing_id=filing_id,
            summary_dict=sample_summary,
            markdown_text="# TCS Q2 FY27\n- Steady growth in BFSI.",
            json_path="data/summaries/tcs_q2.json",
            md_path="data/summaries/tcs_q2.md",
            db_path=test_db,
        )
        assert summary_id == 1

        summaries = list_summaries(limit=10, db_path=test_db)
        assert len(summaries) == 1
        assert summaries[0]["data"]["nse_symbol"] == "TCS"

        fetched = get_summary_by_id(summary_id, db_path=test_db)
        assert fetched is not None
        assert fetched["id"] == summary_id
        assert fetched["markdown_text"].startswith("# TCS Q2 FY27")
        assert get_summary_by_id(999, db_path=test_db) is None

        stats = get_pipeline_stats(db_path=test_db)
        assert stats["filings_by_status"].get("processed") == 1
        assert stats["total_summaries"] == 1
    finally:
        _cleanup_test_db()

    print("Storage self-test OK")
