"""Step 1b: turn the raw TracingInsights JSON into one tidy laps table.

Output: data/processed/laps.parquet (one row per driver per lap, all races).
"""
import json
import logging

import numpy as np
import pandas as pd

from config import PROCESSED_DIR, RAW_DIR, SEASON_NOTES, SEASONS

log = logging.getLogger("build_laps")
SKIPPED: list[str] = []  # "season race: reason", filled by build()

# Abbreviated FastF1 names in session_laptimes.json -> readable names.
COLUMN_MAP = {
    "drv": "driver",
    "team": "team",
    "lap": "lap_number",
    "time": "lap_time_s",
    "sesT": "session_time_s",
    "pos": "position",
    "compound": "compound",
    "life": "tyre_life",
    "fresh": "fresh_tyre",
    "stint": "stint",
    "pin": "pit_in_time_s",
    "pout": "pit_out_time_s",
    "status": "track_status",
    "iacc": "is_accurate",
    "wR": "rainfall",
    "ff1G": "fastf1_generated",
}

WET_COMPOUNDS = {"INTERMEDIATE", "WET"}


DRY_COMPOUNDS = {"SOFT", "MEDIUM", "HARD"}
# Pre-2019 Pirelli names, softest first. 2018 races each used three of these;
# we relabel them SOFT / MEDIUM / HARD within the race (the 2019+ convention).
OLD_SOFTNESS = ["HYPERSOFT", "ULTRASOFT", "SUPERSOFT", "SOFT", "MEDIUM", "HARD", "SUPERHARD"]
GREEN_SHARE_FLAG = 0.5  # flag races with fewer than half their laps under green
# Same track, different label upstream. "Kuala Lumpur" is the 2026 Bahrain GP, which really was held
# at Sepang in Malaysia (so it must NOT be merged with Sakhir).
CIRCUIT_ALIASES = {"Losail": "Lusail", "Kuala Lumpur": "Sepang"}


def relabel_compounds(names: pd.Series) -> pd.Series:
    """Map a race's compounds onto SOFT/MEDIUM/HARD if it used old Pirelli names."""
    dry = [c for c in OLD_SOFTNESS if c in set(names)]
    if set(dry) <= DRY_COMPOUNDS:
        return names  # already 2019+ labels
    if len(dry) != 3:
        raise ValueError(f"can't relabel compounds {dry}")
    return names.replace(dict(zip(dry, ["SOFT", "MEDIUM", "HARD"])))


def green_share(df: pd.DataFrame, total_laps: int) -> float:
    """Leader's laps with no SC, VSC or red flag, as a share of the race distance.

    Dividing by the scheduled distance (not laps completed) catches races cut
    short, e.g. 2021 Belgium: 3 laps recorded of 39 listed.
    """
    lead = df[df["position"] == 1].drop_duplicates("lap_number")["track_status"].fillna("")
    return float((~lead.str.contains("[4567]")).sum() / total_laps)


def pit_window(df: pd.DataFrame, raw: dict, info: dict | None) -> pd.DataFrame:
    """The stretch around the pit lane: end of sector 2 on this lap to end of sector 1 on the next.

    Adds window_start_s, window_s (duration), window_cond (GREEN / SC / VSC if that held for the whole
    window, else MIXED) and window_since_s (seconds since that condition began). Used to measure pit loss.
    """
    w = pd.DataFrame({"drv": raw["drv"], "lap": raw["lap"], "s1": raw["s1T"], "s2": raw["s2T"]}, index=df.index)
    w[["lap", "s1", "s2"]] = w[["lap", "s1", "s2"]].apply(pd.to_numeric, errors="coerce")
    w = w.sort_values(["drv", "lap"])
    nxt = w.groupby("drv")[["lap", "s1"]].shift(-1)
    end = nxt["s1"].where((nxt["lap"] == w["lap"] + 1) & (nxt["s1"] > w["s2"]))
    df["window_start_s"] = w["s2"]
    df["window_s"] = end - w["s2"]
    df["window_cond"], df["window_since_s"] = None, np.nan
    if info is None:
        return df
    codes = {"1": "GREEN", "4": "SC", "6": "VSC", "7": "VSC"}
    runs = []                                        # (start time, condition), merging repeats such as 6 -> 7
    for time, code in zip(info["track_status"]["Time"], info["track_status"]["Status"]):
        cond = codes.get(code, "OTHER")
        if not runs or runs[-1][1] != cond:
            runs.append((float(time), cond))
    starts = np.array([r[0] for r in runs])
    ok = df["window_s"].notna()
    a = np.searchsorted(starts, df.loc[ok, "window_start_s"], "right") - 1
    b = np.searchsorted(starts, df.loc[ok, "window_start_s"] + df.loc[ok, "window_s"], "right") - 1
    df.loc[ok, "window_cond"] = [runs[i][1] if i == j and i >= 0 else "MIXED" for i, j in zip(a, b)]
    df.loc[ok, "window_since_s"] = df.loc[ok, "window_start_s"] - starts[a]
    return df


def load_race(race_dir, season: dict) -> pd.DataFrame:
    """Read one race folder and return its laps with readable columns."""
    race = race_dir / "Race"
    raw = json.loads((race / "session_laptimes.json").read_text())
    info_path = race / "session_info.json"
    # 2018 Australia has no session_info.json upstream: fall back to the lap data.
    info = json.loads(info_path.read_text()) if info_path.exists() else None

    df = pd.DataFrame({new: raw[old] for old, new in COLUMN_MAP.items()})
    df = df.replace({"None": np.nan, "UNKNOWN": np.nan})  # missing values
    df["compound_name"] = df["compound"]
    df["compound"] = relabel_compounds(df["compound"])

    for col in ["lap_time_s", "session_time_s", "pit_in_time_s", "pit_out_time_s"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["lap_number", "position", "tyre_life", "stint"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    for col in ["fresh_tyre", "is_accurate", "rainfall", "fastf1_generated"]:
        df[col] = df[col].astype("boolean")
    df["track_status"] = df["track_status"].astype("string")

    df = pit_window(df, raw, info)
    df["pit_in"] = df["pit_in_time_s"].notna()
    df["pit_out"] = df["pit_out_time_s"].notna()

    df.insert(0, "season", season["season"])
    df.insert(1, "era", season["era"])
    if info:
        df.insert(2, "event_name", info["session_info"]["Meeting"]["Name"])
        df["circuit"] = info["session_info"]["Meeting"]["Circuit"]["ShortName"]
        df["race_date"] = pd.to_datetime(info["session_info"]["StartDate"])
        df["race_total_laps"] = int(info["total_laps"])
    else:
        df.insert(2, "event_name", race_dir.name)
        df["circuit"] = None  # filled from the same event in other seasons
        df["race_date"] = pd.to_datetime(pd.Series(raw["lSD"]).replace("None", np.nan)).min().normalize()
        df["race_total_laps"] = int(df["lap_number"].max())
    df["race_has_session_info"] = info is not None
    df["race_rainfall"] = bool(df["rainfall"].fillna(False).any())
    df["race_wet_tyres_used"] = bool(df["compound"].isin(WET_COMPOUNDS).any())
    df["race_green_share"] = round(green_share(df, df["race_total_laps"].iloc[0]), 3)
    df["race_low_green"] = df["race_green_share"] < GREEN_SHARE_FLAG
    df["season_note"] = SEASON_NOTES.get(season["season"])
    return df


def build() -> pd.DataFrame:
    frames = []
    SKIPPED.clear()
    for season in SEASONS:
        season_dir = RAW_DIR / str(season["season"])
        for race_dir in sorted(p for p in season_dir.iterdir() if (p / "Race").is_dir()):
            if "sprint" in race_dir.name.lower():
                continue
            try:
                frames.append(load_race(race_dir, season))
            except Exception as exc:  # log and skip broken races
                log.warning("Skipped %s %s: %s", season["season"], race_dir.name, exc)
                SKIPPED.append(f"{season['season']} {race_dir.name}: {exc}")

    laps = pd.concat(frames, ignore_index=True)
    known = laps.dropna(subset=["circuit"]).groupby("event_name")["circuit"].agg(lambda c: c.mode()[0])
    laps["circuit"] = laps["circuit"].fillna(laps["event_name"].map(known)).replace(CIRCUIT_ALIASES)

    # No round number in the data: number races by date within each season.
    order = laps[["season", "event_name", "race_date"]].drop_duplicates()
    order["round"] = order.groupby("season")["race_date"].rank(method="dense").astype(int)
    laps = laps.merge(order, on=["season", "event_name", "race_date"])

    cols = ["season", "era", "round", "event_name", "circuit", "race_date", "driver", "team",
            "lap_number", "lap_time_s", "session_time_s", "position", "compound", "compound_name",
            "tyre_life", "fresh_tyre", "stint", "pit_in", "pit_out",
            "pit_in_time_s", "pit_out_time_s", "window_start_s", "window_s", "window_cond", "window_since_s", "track_status", "is_accurate",
            "fastf1_generated", "race_total_laps", "race_rainfall", "race_wet_tyres_used",
            "race_green_share", "race_low_green", "race_has_session_info", "season_note"]
    return laps[cols].sort_values(["season", "round", "driver", "lap_number"]).reset_index(drop=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    laps = build()
    laps.to_parquet(PROCESSED_DIR / "laps.parquet", index=False)
    print(f"Saved {len(laps):,} laps to data/processed/laps.parquet")
