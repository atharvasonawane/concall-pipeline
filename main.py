from __future__ import annotations

import logging

import uvicorn

import config
import storage


def main() -> None:
    """Initialize SQLite storage, print startup info, and run the FastAPI server."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    storage.init_db()

    print("=" * 60)
    print("NSE/BSE Concall Transcript Pipeline")
    print(f"  HTTP : http://localhost:{config.PORT}")
    print(f"  WS   : ws://localhost:{config.PORT}/ws")
    print(f"  Poll : every {config.POLL_INTERVAL_SECONDS}s ({len(config.TARGET_COMPANIES)} companies)")
    print("=" * 60)

    uvicorn.run(
        "stages.serve:app",
        host=config.HOST,
        port=config.PORT,
        reload=False,
    )


if __name__ == "__main__":
    main()
