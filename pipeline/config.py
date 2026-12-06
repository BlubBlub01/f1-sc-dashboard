"""Shared settings: which seasons to load and where files live."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"


def era_for(year: int) -> str:
    if year <= 2021:
        return "2018-21: high downforce, 13-inch tyres"
    if year <= 2025:
        return "2022-25: ground effect, 18-inch tyres"
    return "2026 regulations"


SEASONS = [
    {"season": y, "era": era_for(y), "repo": f"https://github.com/TracingInsights/{y}"}
    for y in range(2018, 2027)
]

# Seasons to flag in outputs (not excluded).
SEASON_NOTES = {2020: "shortened COVID calendar"}

# Only these race-level files are checked out (the repos are huge).
SPARSE_PATTERNS = [
    "*/Race/session_laptimes.json",
    "*/Race/rcm.json",
    "*/Race/session_info.json",
]
