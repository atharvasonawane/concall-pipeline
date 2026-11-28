from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Company:
    name: str
    sector: str
    nse_symbol: str
    bse_code: str


GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
MAP_MODEL: str = os.getenv("MAP_MODEL", "gemini-3.5-flash-lite")
REDUCE_MODEL: str = os.getenv("REDUCE_MODEL", "gemini-3.8-flash")
POLL_INTERVAL_SECONDS: int = int(os.getenv("POLL_INTERVAL_SECONDS", "120"))
HOST: str = os.getenv("HOST", "0.0.0.0")
PORT: int = int(os.getenv("PORT", "8000"))

DATA_DIR: Path = Path(os.getenv("DATA_DIR", "data"))
RAW_DIR: Path = DATA_DIR / "raw"
SUMMARIES_DIR: Path = DATA_DIR / "summaries"
DB_PATH: Path = Path(os.getenv("DB_PATH", str(DATA_DIR / "pipeline.db")))

RAW_DIR.mkdir(parents=True, exist_ok=True)
SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COMPANIES: list[Company] = [
    Company(
        name="HDFC Bank Ltd",
        sector="Banking",
        nse_symbol="HDFCBANK",
        bse_code="500180",
    ),
    Company(
        name="Tata Consultancy Services Ltd",
        sector="IT Services",
        nse_symbol="TCS",
        bse_code="532540",
    ),
    Company(
        name="Maruti Suzuki India Ltd",
        sector="Automobiles",
        nse_symbol="MARUTI",
        bse_code="532500",
    ),
    Company(
        name="Sun Pharmaceutical Industries Ltd",
        sector="Pharmaceuticals",
        nse_symbol="SUNPHARMA",
        bse_code="524715",
    ),
    Company(
        name="Bharti Airtel Ltd",
        sector="Telecom",
        nse_symbol="BHARTIARTL",
        bse_code="532454",
    ),
    Company(
        name="Larsen & Toubro Ltd",
        sector="Infrastructure",
        nse_symbol="LT",
        bse_code="500510",
    ),
]


if __name__ == "__main__":
    print(f"MAP_MODEL={MAP_MODEL}, REDUCE_MODEL={REDUCE_MODEL}")
    print(f"DATA_DIR={DATA_DIR}, DB_PATH={DB_PATH}")
    print(f"TARGET_COMPANIES ({len(TARGET_COMPANIES)}): {[c.nse_symbol for c in TARGET_COMPANIES]}")
