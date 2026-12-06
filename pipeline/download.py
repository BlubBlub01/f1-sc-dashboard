"""Step 1a: fetch race-level files from TracingInsights with a sparse clone.

Shallow (--depth 1), blobless (--filter=blob:none) and sparse: git only
downloads the few JSON files we ask for, not the telemetry.
Run again to refresh: existing clones are re-pulled.
"""
import subprocess

from config import RAW_DIR, SEASONS, SPARSE_PATTERNS


def run(cmd, cwd=None):
    print("  $", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def fetch(season: dict) -> None:
    target = RAW_DIR / str(season["season"])
    if not (target / ".git").exists():
        run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
             season["repo"], str(target)])
    else:
        # Upstream rewrites its history, so a plain pull fails: take the latest snapshot instead.
        run(["git", "fetch", "--depth", "1", "origin"], cwd=target)
        run(["git", "reset", "--hard", "FETCH_HEAD"], cwd=target)
    run(["git", "sparse-checkout", "set", "--no-cone", *SPARSE_PATTERNS], cwd=target)


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for s in SEASONS:
        print(f"Season {s['season']}")
        fetch(s)
