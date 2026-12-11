"""App settings, read from environment variables and backend/.env.

Secrets never leave the backend: nothing in here is ever sent to the frontend.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = BACKEND_DIR.parent

# Real environment variables win over the .env file (override=False).
load_dotenv(BACKEND_DIR / ".env", override=False)

# Demo location: Purdue University, West Lafayette, IN (Purdue Memorial Union).
PURDUE_LAT = 40.4247
PURDUE_LNG = -86.9110


@dataclass(frozen=True)
class Settings:
    google_places_key: str
    gemini_api_key: str
    places_cache_ttl_s: int


def get_settings() -> Settings:
    return Settings(
        google_places_key=os.getenv("GOOGLE_PLACES_KEY", "").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        # Places content (other than place IDs) is kept in memory only, briefly.
        places_cache_ttl_s=int(os.getenv("PLACES_CACHE_TTL_S", "3600")),
    )
