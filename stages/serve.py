from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

import config
import storage
from stages.extract import ScannedPDFError, extract_pdf_text
from stages.ingest import poll_all_companies
from stages.summarize import save_summary, summarize_transcript

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_STATIC_INDEX = _PROJECT_ROOT / "static" / "index.html"
_COMPANY_LOOKUP: dict[str, str] = {c.nse_symbol: c.name for c in config.TARGET_COMPANIES}

runtime_state: dict[str, Any] = {
    "poller_status": "idle",
    "last_poll_at": None,
    "currently_processing": None,
    "last_error": None,
}


class ConnectionManager:
    """Manage active WebSocket clients and broadcast JSON payloads."""

    def __init__(self) -> None:
        self.active_connections: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        """Accept a WebSocket connection and register it."""
        await ws.accept()
        self.active_connections.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        """Remove a WebSocket connection from the active set."""
        self.active_connections.discard(ws)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        """Broadcast JSON payload to all active clients, dropping dead sockets."""
        dead: list[WebSocket] = []
        for ws in list(self.active_connections):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


manager = ConnectionManager()


async def process_filing(filing: dict[str, Any]) -> dict[str, Any] | None:
    """Extract, summarize, persist, and broadcast a single pending filing."""
    filing_id = int(filing["id"])
    nse_symbol = str(filing.get("nse_symbol") or "")
    pdf_path = str(filing.get("pdf_path") or "")

    runtime_state["currently_processing"] = f"{nse_symbol} (#{filing_id})"
    try:
        if not pdf_path:
            raise FileNotFoundError(f"Missing pdf_path for filing #{filing_id}")

        extracted = await asyncio.to_thread(extract_pdf_text, pdf_path)

        metadata: dict[str, str] = {
            "company": _COMPANY_LOOKUP.get(nse_symbol, nse_symbol),
            "scrip_code": str(filing.get("scrip_code") or ""),
            "nse_symbol": nse_symbol,
            "source": str(filing.get("source") or ""),
            "source_url": str(filing.get("source_url") or ""),
        }
        summary, markdown_text = await asyncio.to_thread(
            summarize_transcript,
            extracted.text,
            metadata,
        )
        json_path, md_path = await asyncio.to_thread(save_summary, summary, markdown_text)

        summary_dict = summary.model_dump()
        summary_id = await asyncio.to_thread(
            storage.save_summary_record,
            filing_id,
            summary_dict,
            markdown_text,
            str(json_path),
            str(md_path),
        )
        await asyncio.to_thread(storage.update_filing_status, filing_id, "processed")

        saved_record = await asyncio.to_thread(storage.get_summary_by_id, summary_id)
        created_at = (
            saved_record["created_at"]
            if saved_record is not None
            else datetime.now(timezone.utc).isoformat()
        )

        await manager.broadcast(
            {
                "event": "new_summary",
                "id": summary_id,
                "data": summary_dict,
                "markdown": markdown_text,
                "created_at": created_at,
            }
        )
        return saved_record

    except ScannedPDFError as exc:
        logger.warning("Skipping scanned PDF for %s (filing #%d): %s", nse_symbol, filing_id, exc)
        await asyncio.to_thread(
            storage.update_filing_status,
            filing_id,
            "skipped_scanned",
            error_message=str(exc),
        )
        return None
    except Exception as exc:
        logger.exception("Failed processing %s (filing #%d): %s", nse_symbol, filing_id, exc)
        runtime_state["last_error"] = str(exc)
        await asyncio.to_thread(
            storage.update_filing_status,
            filing_id,
            "failed",
            error_message=str(exc),
        )
        return None
    finally:
        runtime_state["currently_processing"] = None


async def run_poll_cycle() -> None:
    """Ingest new exchange filings and process all pending filings sequentially."""
    try:
        runtime_state["poller_status"] = "polling"
        await asyncio.to_thread(poll_all_companies, 120, 1)

        pending = await asyncio.to_thread(storage.get_pending_filings)
        if pending:
            runtime_state["poller_status"] = "processing"
            for idx, filing in enumerate(pending):
                await process_filing(filing)
                if idx < len(pending) - 1:
                    await asyncio.sleep(2)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.exception("Poll cycle error: %s", exc)
        runtime_state["last_error"] = str(exc)
    finally:
        runtime_state["last_poll_at"] = datetime.now(timezone.utc).isoformat()
        if runtime_state["poller_status"] != "stopped":
            runtime_state["poller_status"] = "sleeping"


async def _background_poller() -> None:
    """Run an immediate poll cycle on startup, then poll on a fixed interval."""
    try:
        await run_poll_cycle()
        while True:
            runtime_state["poller_status"] = "sleeping"
            await asyncio.sleep(config.POLL_INTERVAL_SECONDS)
            await run_poll_cycle()
    except asyncio.CancelledError:
        runtime_state["poller_status"] = "stopped"
        raise


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize database and manage the background poller lifecycle."""
    storage.init_db()
    poller_task = asyncio.create_task(_background_poller(), name="pipeline-poller")
    try:
        yield
    finally:
        poller_task.cancel()
        try:
            await poller_task
        except asyncio.CancelledError:
            pass
        runtime_state["poller_status"] = "stopped"


app = FastAPI(title="NSE/BSE Concall Transcript Pipeline", lifespan=lifespan)


@app.get("/")
async def index() -> Any:
    """Serve the frontend SPA if present, otherwise return API status JSON."""
    if _STATIC_INDEX.is_file():
        return FileResponse(_STATIC_INDEX)
    return {"status": "API running — UI not built yet"}


@app.get("/api/summaries")
async def get_summaries() -> dict[str, Any]:
    """List the most recent concall summaries."""
    summaries = await asyncio.to_thread(storage.list_summaries, 50)
    return {"summaries": summaries}


@app.get("/api/summaries/{summary_id}")
async def get_summary(summary_id: int) -> dict[str, Any]:
    """Fetch a single summary record by ID."""
    summary = await asyncio.to_thread(storage.get_summary_by_id, summary_id)
    if summary is None:
        raise HTTPException(status_code=404, detail="Summary not found")
    return summary


@app.get("/api/health")
async def health() -> dict[str, Any]:
    """Return runtime poller state, WebSocket client count, and SQLite stats."""
    stats = await asyncio.to_thread(storage.get_pipeline_stats)
    return {
        "poller_status": runtime_state["poller_status"],
        "last_poll_at": runtime_state["last_poll_at"],
        "currently_processing": runtime_state["currently_processing"],
        "last_error": runtime_state["last_error"],
        "connected_ws_clients": len(manager.active_connections),
        "poll_interval_seconds": config.POLL_INTERVAL_SECONDS,
        "companies_tracked": len(config.TARGET_COMPANIES),
        "stats": stats,
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """Accept WebSocket clients, send initial stats, and handle pings/disconnects."""
    await manager.connect(websocket)
    try:
        stats = await asyncio.to_thread(storage.get_pipeline_stats)
        await websocket.send_json({"event": "connected", "stats": stats})
        while True:
            msg = await websocket.receive_text()
            if msg.strip().lower() == "ping":
                await websocket.send_json({"event": "pong"})
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.debug("WebSocket error: %s", exc)
    finally:
        manager.disconnect(websocket)


if __name__ == "__main__":
    route_paths = [getattr(r, "path", str(r)) for r in app.routes]
    print("Registered routes:", route_paths)
