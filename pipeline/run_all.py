"""Run the whole data pipeline and print a summary.

    python pipeline/run_all.py            # build from data already downloaded
    python pipeline/run_all.py --download # fetch / refresh the raw data first
"""
import logging
import sys

import pandas as pd

import build_events
import build_laps
import download
import models
from config import PROCESSED_DIR, RAW_DIR, SEASONS


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if "--download" in sys.argv:
        for s in SEASONS:
            download.fetch(s)
    else:
        for s in SEASONS:  # fetch only seasons not downloaded yet
            if not (RAW_DIR / str(s["season"]) / ".git").exists():
                download.fetch(s)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    laps = build_laps.build()
    laps.to_parquet(PROCESSED_DIR / "laps.parquet", index=False)
    events, dec, issues = build_events.build()
    events.to_parquet(PROCESSED_DIR / "events.parquet", index=False)
    dec.to_parquet(PROCESSED_DIR / "decisions.parquet", index=False)
    models.fit_all()  # refit model parameters on the fresh data

    races = laps.drop_duplicates(["season", "round"])
    print("\n=== Races loaded per season ===")
    print(races.groupby("season").size().to_string())
    print("Skipped races:", "; ".join(build_laps.SKIPPED) or "none")
    no_info = races[~races["race_has_session_info"]]
    for _, r in no_info.iterrows():
        print(f"Loaded with fallbacks (no session_info.json): {r['season']} {r['event_name']}")

    used = events[events["included"]]
    print("\n=== SC / VSC events per season (used in analysis) ===")
    print(used.groupby(["season", "type"]).size().unstack(fill_value=0).to_string())
    print("\n=== SC / VSC events per era ===")
    print(used.groupby(["era", "type"]).size().unstack(fill_value=0).to_string())
    print("\nEvents left out:")
    print(events["excluded_reason"].value_counts().to_string())

    print(f"\n=== Decisions: {len(dec)} ===")
    print(f"Share who pitted: {(dec['decision'] == 'PIT').mean():.1%}")
    print(dec.groupby("event_type")["decision"]
          .apply(lambda s: f"{(s == 'PIT').mean():.1%} pitted").to_string())
    print(dec.groupby("era")["decision"]
          .apply(lambda s: f"{(s == 'PIT').mean():.1%} pitted ({len(s)} decisions)").to_string())

    print("\n=== Flags ===")
    for season, note in races.dropna(subset=["season_note"]).groupby("season")["season_note"].first().items():
        n = len(races[races["season"] == season])
        print(f"{season}: {note} ({n} races, {len(used[used['season'] == season])} events used, "
              f"{len(dec[dec['season'] == season])} decisions)")
    low = races[races["race_low_green"]]
    print(f"Races with under half their laps under green ({len(low)}):")
    for _, r in low.iterrows():
        n_used = len(used[(used["season"] == r["season"]) & (used["round"] == r["round"])])
        print(f"  {r['season']} {r['event_name']}: {r['race_green_share']:.0%} green, "
              f"{n_used} events used")

    if issues:
        print("\n=== Issues ===")
        for msg in issues:
            print("-", msg)


if __name__ == "__main__":
    main()
