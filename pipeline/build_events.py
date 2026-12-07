"""Step 2: find Safety Car / VSC events and each driver's pit-or-stay decision.

Plain-English rules (also in the README):
- We read the track status from the RACE LEADER's laps, so "lap 30" means
  the leader's lap 30. A lap is under caution if its status contains
  '4' (Safety Car) or '6'/'7' (Virtual Safety Car deployed / ending).
- An event = a run of consecutive caution laps. If any lap has a Safety
  Car it counts as SC, otherwise VSC.
- Dropped: events with a red flag ('5'), events on lap 1 (no "lap before"
  to measure from), wet races (intermediate/wet tyres or rainfall), and
  events where many cars log 2+ pit entries (field routed through the pit lane).
- Decision: every driver still running when the caution came out.
  PIT = they entered the pit lane between the moment the SC/VSC was
  deployed and the end of the event's last lap. Otherwise STAY.
- Skipped drivers: those who pitted just before the caution (the snapshot still shows
  their old tyres) and those whose earlier tyre change the feed missed (e.g. 2018 China).
- two_compounds_used: has the driver already run two different dry compounds
  before the caution (the rule every driver must meet in a dry race)?
- Position, tyres and gaps are measured at the end of the lap before
  the caution (the last "normal" snapshot).

Outputs: data/processed/events.parquet and data/processed/decisions.parquet
"""
import json

import numpy as np
import pandas as pd

from config import PROCESSED_DIR, RAW_DIR

RACE_KEYS = ["season", "round"]
CAUTION_CODES = ("4", "6", "7")
DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
# If this share of the field logs 2+ pit entries in one caution, the cars were routed
# through the pit lane (e.g. 2025 Canada) or the pit data is broken: not a team decision.
MULTI_PIT_SHARE = 0.25


def leader_laps(race: pd.DataFrame) -> pd.DataFrame:
    """One row per lap number: the leader's status and end-of-lap time."""
    lead = race[race["position"] == 1].drop_duplicates("lap_number")
    lead = lead.set_index("lap_number")[["track_status", "session_time_s"]]
    # Fill any lap with no recorded leader using the earliest finisher of that lap.
    all_laps = race.sort_values("session_time_s").drop_duplicates("lap_number")
    all_laps = all_laps.set_index("lap_number")[["track_status", "session_time_s"]]
    return lead.combine_first(all_laps).sort_index()


def deploy_times(season: int, event_name: str) -> list[float]:
    """Session times when race control switched to SC ('4') or VSC ('6')."""
    path = RAW_DIR / str(season) / event_name / "Race" / "session_info.json"
    if not path.exists():  # e.g. 2018 Australia: fall back to lap boundaries
        return []
    ts = json.loads(path.read_text())["track_status"]
    return [t for t, s in zip(ts["Time"], ts["Status"]) if s in ("4", "6")]


def stale_tyre_laps(race: pd.DataFrame) -> pd.Series:
    """Per driver, the first lap after a pit stop that the feed failed to record as a tyre change
    (same stint, tyre age just carries on). From then on that driver's tyre data is wrong."""
    r = race.sort_values(["driver", "lap_number"])
    prev = r.groupby("driver")[["pit_in", "stint", "tyre_life"]].shift()
    bad = (prev["pit_in"].eq(True) & (r["lap_number"] > 2) & (r["stint"] == prev["stint"])
           & (r["tyre_life"] == prev["tyre_life"] + 1))
    return r[bad.fillna(False).astype(bool)].groupby("driver")["lap_number"].min()


def find_events(race: pd.DataFrame) -> list[dict]:
    lead = leader_laps(race)
    caution = lead["track_status"].fillna("").map(lambda s: any(c in s for c in CAUTION_CODES))
    events, start = [], None
    laps = list(lead.index)
    for i, lap in enumerate(laps):
        if caution[lap] and start is None:
            start = lap
        last = i == len(laps) - 1
        if start is not None and (last or not caution[laps[i + 1]]):
            statuses = "".join(lead.loc[start:lap, "track_status"].fillna(""))
            events.append({
                "start_lap": int(start), "end_lap": int(lap),
                "length_laps": int(lap - start + 1),
                "type": "SC" if "4" in statuses else "VSC",
                "red_flag": "5" in statuses,
                # Window when the leader was on the caution laps.
                "window_start_s": float(lead["session_time_s"].get(start - 1, np.nan)),
                "window_end_s": float(lead.loc[lap, "session_time_s"]),
                "first_lap_end_s": float(lead.loc[start, "session_time_s"]),
            })
            start = None
    return events


def build():
    laps = pd.read_parquet(PROCESSED_DIR / "laps.parquet")
    event_rows, decision_rows, issues = [], [], []
    skipped = {"just pitted": 0, "tyre data wrong": 0}

    for (season, rnd), race in laps.groupby(RACE_KEYS):
        meta = race.iloc[0]
        wet = bool(meta["race_rainfall"] or meta["race_wet_tyres_used"])
        total = int(meta["race_total_laps"])
        deploys = deploy_times(season, meta["event_name"])
        flags = {k: meta[k] for k in ("circuit", "race_green_share", "race_low_green", "season_note")}

        # Who finished: crossed the line after the winner took the flag.
        last = race.sort_values("lap_number").groupby("driver").tail(1).set_index("driver")
        finish_time = race.loc[race["position"] == 1, "session_time_s"].max()
        finished = last["session_time_s"] >= finish_time - 1

        stale = stale_tyre_laps(race)

        for n, ev in enumerate(find_events(race), start=1):
            ev_id = f"{season}-{rnd:02d}-{n}"
            reason = ("red flag" if ev["red_flag"] else "wet race" if wet
                      else "starts on lap 1" if ev["start_lap"] == 1 else None)
            win_start = 0 if np.isnan(ev["window_start_s"]) else ev["window_start_s"]
            in_win = race[race["pit_in_time_s"].between(win_start, ev["window_end_s"])]
            multi = (in_win.groupby("driver").size() >= 2).sum() / race["driver"].nunique()
            if reason is None and multi >= MULTI_PIT_SHARE:
                reason = "pit-lane drive-through / unreliable pit data"
            # Exact deployment moment from race control, accepted only if it falls
            # inside the leader's first caution lap (guards against clock offsets,
            # e.g. 2020 Austria). Otherwise use the start of that lap.
            in_window = [t for t in deploys
                         if (np.isnan(ev["window_start_s"]) or t >= ev["window_start_s"] - 5)
                         and t <= ev["first_lap_end_s"]]
            deploy_s = min(in_window) if in_window else ev["window_start_s"]
            event_rows.append({
                "event_id": ev_id, "season": season, "era": meta["era"], "round": rnd,
                "event_name": meta["event_name"], "type": ev["type"],
                "start_lap": ev["start_lap"], "end_lap": ev["end_lap"],
                "length_laps": ev["length_laps"], "race_total_laps": total,
                "deploy_time_s": deploy_s, "end_time_s": ev["window_end_s"],
                "included": reason is None, "excluded_reason": reason,
                **flags,
            })
            if reason:
                continue
            if not in_window:
                issues.append(f"{ev_id}: no race-control deploy time found, used lap start")

            S = ev["start_lap"]
            before = race[race["lap_number"] == S - 1].dropna(subset=["position"])
            before = before.sort_values("position").reset_index(drop=True)
            gap_prev = before["session_time_s"].diff()            # to car ahead
            gap_next = -before["session_time_s"].diff(-1)          # to car behind

            for i, row in before.iterrows():
                drv = row["driver"]
                still_running = last.loc[drv, "lap_number"] > S or finished[drv]
                if not still_running:
                    continue
                d = race[race["driver"] == drv]
                # Not a real choice, or not judgeable: stopped just before the caution (the snapshot
                # still shows the old tyres), or the feed missed an earlier tyre change.
                if ((d["lap_number"] >= S - 1) & (d["pit_in_time_s"] < deploy_s)).any():
                    skipped["just pitted"] += 1
                    continue
                if stale.get(drv, np.inf) <= S - 1:
                    skipped["tyre data wrong"] += 1
                    continue
                # Two-compound rule: dry compounds used on laps before the caution.
                used = d.loc[d["lap_number"] <= S - 1, "compound"]
                n_compounds = used[used.isin(DRY_COMPOUNDS)].nunique()
                pitted = d["pit_in_time_s"].between(deploy_s, ev["window_end_s"]).any()
                decision_rows.append({
                    "event_id": ev_id, "season": season, "era": meta["era"], "round": rnd,
                    "event_name": meta["event_name"], "event_type": ev["type"],
                    "start_lap": S, "driver": drv, "team": row["team"],
                    "position": int(row["position"]), "compound": row["compound"],
                    "two_compounds_used": bool(n_compounds >= 2),
                    "tyre_age": row["tyre_life"], "laps_remaining": total - (S - 1),
                    "gap_ahead_s": round(gap_prev[i], 3) if i > 0 else np.nan,
                    "gap_behind_s": round(gap_next[i], 3) if i < len(before) - 1 else np.nan,
                    "car_ahead": before.loc[i - 1, "driver"] if i > 0 else None,
                    "decision": "PIT" if pitted else "STAY",
                    "finished": bool(finished[drv]),
                    "final_position": int(last.loc[drv, "position"])
                        if finished[drv] and pd.notna(last.loc[drv, "position"]) else np.nan,
                    **flags,
                })

    events = pd.DataFrame(event_rows)
    dec = pd.DataFrame(decision_rows)
    # Decision of the car directly ahead (same event).
    ahead = dec[["event_id", "driver", "decision"]].rename(
        columns={"driver": "car_ahead", "decision": "car_ahead_decision"})
    dec = dec.merge(ahead, on=["event_id", "car_ahead"], how="left")
    dec["tyre_age"] = dec["tyre_age"].astype("Int64")
    dec["final_position"] = dec["final_position"].astype("Int64")
    issues.append(f"decisions skipped: {skipped}")
    return events, dec, issues


if __name__ == "__main__":
    events, dec, issues = build()
    events.to_parquet(PROCESSED_DIR / "events.parquet", index=False)
    dec.to_parquet(PROCESSED_DIR / "decisions.parquet", index=False)
    print(f"Saved {len(events)} events and {len(dec)} decisions")
    for msg in issues:
        print("ISSUE:", msg)
