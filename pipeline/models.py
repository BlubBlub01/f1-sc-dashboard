"""Simple, explainable models for pit-or-stay decisions under SC / VSC.

Four pieces, each explainable in two sentences:

1. Tyre degradation: a car loses a fixed amount of time per lap of tyre age,
   depending on era and compound, plus a fixed offset per compound. We measure
   it on clean green-flag laps, comparing each driver against their own laps in the same race.
2. Track parameters: pit loss = extra time a pitting car needs for the stretch around the pit lane
   versus cars that passed the same spot within 20 s and stayed out (green, SC or VSC).
   Overtaking difficulty = on-track passes per green lap, turned into the pace
   advantage (s/lap) you need to pass: 0.3 s at the easiest track, 1.5 s at Monaco.
   Both blend this track's own data in this era with the same track in other eras and the era's
   typical value: the more stops (or races) of its own a track has, the more its own data counts.
3. simulate(): plays out the rest of the race 2,000 times for you and 5 cars
   ahead / 5 behind, once if you PIT and once if you STAY, under green, SC or VSC,
   with random caution length, rival decisions and car pace. Passing is lap by lap:
   a car gets past once it has caught you and is faster by the track's threshold on that lap.
4. Profiles: Balanced maximises expected points, Protect maximises the chance of
   finishing no worse than a floor, Attack maximises the chance of hitting a stretch target.

Every assumption is a named constant below. Fitted values are cached in
data/processed/model_params.json (rebuild with `python pipeline/models.py`).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import PROCESSED_DIR

# ---------------------------------------------------------------- assumptions
# Tyre degradation
FUEL_S_PER_LAP = 0.05          # lap time gained per lap of fuel burned (+ track rubbering in).
                               # Brief said 0.03; the data itself implies 0.05 (see README).
DEG_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
# Compound offsets are forced into the order SOFT <= MEDIUM <= HARD (out-of-order neighbours share one offset).
DEG_MAX_ABS_DELTA_S = 4.0      # drop laps >4 s off the race median (traffic, damage, errors)
QUAD_MIN_IMPROVEMENT = 0.01    # use a quadratic only if it cuts the error by more than 1%

# Pit loss
PIT_REF_WINDOW_S = 20.0        # compare with cars that passed the same spot within +/- 20 s
CAUTION_MIN_AGE_S = 10.0       # skip SC/VSC stops in the first 10 s: the field hasn't slowed down yet
SC_MAX_AGE_S = 120.0           # skip SC stops after 2 min: the queue has formed, and the model bunches cars itself
PIT_LOSS_MAX_S = 60.0          # ignore "stops" longer than this (repairs, penalties)
PIT_SHRINK_STOPS = 10          # k: estimate = (n x own value + k x fallback) / (n + k), n = stops
GREEN_LOSS_RANGE_S = (15.0, 35.0)             # plausible green stop; outside -> next fallback level
CAUTION_SHARE_RANGE = {"SC": (0.30, 0.90), "VSC": (0.50, 0.95)}  # plausible share of the track's green stop

# Overtaking
PASS_THRESHOLD_EASY_S = 0.3    # pace advantage (s/lap) needed on a lap to pass, easiest track
PASS_THRESHOLD_HARD_S = 1.5    # ... and at the hardest (Monaco-like). Back to the brief's values now that
                               # passing is simulated lap by lap (the earlier x0.7 patch was for the averaging rule).
PASS_SHRINK_RACES = 3          # k for overtaking (same formula, n = dry races)
PASS_RATE_PERCENTILES = (5, 95)  # scale between these percentiles of circuits (outliers clipped)

# Simulation
N_SIMS = 2000
PACK_SIZE = 5                  # cars modelled ahead of and behind you
FIELD_SIZE = {"2018-21": 20, "2022-25": 20, "2026": 22}
DEFAULT_GAP_S = 2.0            # used when a gap is unknown
SC_RESTART_GAP_S = 1.0         # under a full SC the field bunches up to ~1 s per car
RIVAL_TYRE_AGE_SD_LAPS = 5     # rivals' tyre age = yours +/- this (normal noise)
CAR_PACE_SD_S = 0.30           # each car's random pace difference, s/lap, for the rest of the race
                               # (first guess 0.15 overstated how predictable races are; tuned on the backtest)
TYRE_WEAR_UNDER_CAUTION = False  # tyres don't age during the SC/VSC laps
ALLOW_LATER_GREEN_STOP = True  # every car may make one more normal stop later if it's quicker
# Two-compound rule: a driver who hasn't used two dry compounds must stop again (if staying out)
# or fit a different compound (if pitting). If asked to fit the same compound, we switch to:
MUST_CHANGE_TO = {"SOFT": "MEDIUM", "MEDIUM": "HARD", "HARD": "MEDIUM"}
STUCK_GAP_S = 0.3              # a car that catches but can't pass sits this far behind
POINTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]

# Rival pit share default = historical pit rate in similar situations
SIMILAR_LAPS_WINDOW = 10       # "similar" = same SC/VSC type, laps remaining within +/- 10
SIMILAR_MIN_OBS = 30           # otherwise fall back to the overall rate for that type
GREEN_RATE_BIN = 5             # green: per-lap pit rate by 5-lap bins of laps remaining x tyre age
GREEN_RATE_MIN_OBS = 200       # fewer green laps in a bin -> use the laps-remaining bin only

# Strategy profiles
PROTECT_MARGIN = 3             # Protect: default worst acceptable finish = current position + 3
ATTACK_GAIN = 2                # Attack: default stretch target = current position - 2

RANDOM_SEED = 42
PARAMS_PATH = PROCESSED_DIR / "model_params.json"


# ---------------------------------------------------------------- helpers
def era_key(era: str) -> str:
    """'2022-25: ground effect...' -> '2022-25', '2026 regulations' -> '2026'."""
    return era.split(":")[0].split()[0]


def _load_laps() -> pd.DataFrame:
    laps = pd.read_parquet(PROCESSED_DIR / "laps.parquet")
    laps = laps[~(laps["race_rainfall"] | laps["race_wet_tyres_used"])].copy()  # dry races only
    laps["status"] = laps["track_status"].fillna("").astype(str)
    laps["era_key"] = laps["era"].map(era_key)
    return laps.sort_values(["season", "round", "driver", "lap_number"]).reset_index(drop=True)


# ---------------------------------------------------------------- 1. degradation
def fit_degradation(laps: pd.DataFrame) -> dict:
    """delta = offset[compound] + slope[era, compound] * tyre_age (per driver-race)."""
    g = laps[(laps["status"] == "1") & laps["is_accurate"].fillna(False)
             & ~laps["pit_in"] & ~laps["pit_out"] & (laps["lap_number"] > 1)
             & laps["compound"].isin(DEG_COMPOUNDS)
             & laps["lap_time_s"].notna() & laps["tyre_life"].notna()].copy()
    # Fuel-correct to an empty tank, then compare with the race's median green lap.
    g["corrected"] = g["lap_time_s"] - FUEL_S_PER_LAP * (g["race_total_laps"] - g["lap_number"])
    g["delta"] = g["corrected"] - g.groupby(["season", "round"])["corrected"].transform("median")
    g = g[g["delta"].abs() < DEG_MAX_ABS_DELTA_S]
    age = g["tyre_life"].astype(float).to_numpy()

    def design(quadratic: bool, blocks: list[list[str]]) -> pd.DataFrame:
        # One offset column per block of compounds; the block containing SOFT is the 0 baseline.
        X = {f"off|{'+'.join(b)}": g["compound"].isin(b).astype(float).to_numpy()
             for b in blocks if "SOFT" not in b}
        for e in sorted(g["era_key"].unique()):
            for c in DEG_COMPOUNDS:
                mask = ((g["era_key"] == e) & (g["compound"] == c)).to_numpy()
                X[f"slope|{e}|{c}"] = mask * age
                if quadratic:
                    X[f"quad|{e}|{c}"] = mask * age ** 2
        return pd.DataFrame(X, index=g.index)

    def fit(quadratic: bool, blocks: list[list[str]]):
        X = design(quadratic, blocks)
        keys = [g["season"], g["round"], g["driver"]]  # compare each driver against their own laps
        Xd = X - X.groupby(keys).transform("mean")
        yd = g["delta"] - g.groupby(keys)["delta"].transform("mean")
        beta, *_ = np.linalg.lstsq(Xd.to_numpy(), yd.to_numpy(), rcond=None)
        rmse = float(np.sqrt(np.mean((yd.to_numpy() - Xd.to_numpy() @ beta) ** 2)))
        coefs = dict(zip(X.columns, beta))
        offsets = {c: 0.0 for c in DEG_COMPOUNDS}
        for k, v in coefs.items():
            if k.startswith("off|"):
                for c in k[4:].split("+"):
                    offsets[c] = float(v)
        return coefs, offsets, rmse

    def fit_monotonic(quadratic: bool):
        """Enforce SOFT <= MEDIUM <= HARD: if two neighbours are out of order, they share
        one offset (refit), until the order holds (pool-adjacent-violators)."""
        blocks = [[c] for c in DEG_COMPOUNDS]           # softest first
        while True:
            coefs, offsets, rmse = fit(quadratic, blocks)
            vals = [offsets[b[0]] for b in blocks]
            bad = next((i for i in range(len(blocks) - 1) if vals[i] > vals[i + 1]), None)
            if bad is None:
                return coefs, offsets, rmse, blocks
            blocks[bad:bad + 2] = [blocks[bad] + blocks[bad + 1]]

    _, raw_offsets, _ = fit(False, [[c] for c in DEG_COMPOUNDS])
    lin = fit_monotonic(False)
    quad = fit_monotonic(True)
    rmse_lin, rmse_quad = lin[2], quad[2]
    use_quad = (rmse_lin - rmse_quad) / rmse_lin > QUAD_MIN_IMPROVEMENT
    coefs, offsets, _, blocks = quad if use_quad else lin
    out = {"offset": {c: round(v, 4) for c, v in offsets.items()},
           "offset_unconstrained": {c: round(v, 4) for c, v in raw_offsets.items()},
           "offset_blocks": blocks, "slope": {}, "quad": {},
           "rmse_linear": rmse_lin, "rmse_quadratic": rmse_quad,
           "uses_quadratic": bool(use_quad), "n_laps": int(len(g))}
    for k, v in coefs.items():
        kind, *rest = k.split("|")
        if kind in ("slope", "quad"):
            out[kind]["|".join(rest)] = round(float(v), 4)
    return out


# ---------------------------------------------------------------- 2. track parameters
def measure_stops(laps: pd.DataFrame) -> pd.DataFrame:
    """One row per pit stop: time lost around the pit lane vs cars that passed there at the same moment.

    Only the stretch from the end of sector 2 to the end of the next sector 1 is timed. Comparing whole
    laps fails behind a Safety Car: cars that stay out crawl in the queue while the pitted car catches up.
    """
    grp = laps.groupby(["season", "round", "driver"])
    laps = laps.assign(next_out=grp["pit_out"].shift(-1, fill_value=False).astype(bool),
                       next_out_time=grp["pit_out_time_s"].shift(-1))
    laps = laps[laps["window_s"].notna() & laps["window_cond"].isin(["GREEN", "SC", "VSC"]) & (laps["lap_number"] > 1)]
    laps = laps[(laps["window_cond"] == "GREEN") | (laps["window_since_s"] >= CAUTION_MIN_AGE_S)]
    laps = laps[(laps["window_cond"] != "SC") | (laps["window_since_s"] <= SC_MAX_AGE_S)]
    inside = ((laps["pit_in_time_s"] >= laps["window_start_s"])
              & (laps["next_out_time"] <= laps["window_start_s"] + laps["window_s"]))
    stops = laps[laps["pit_in"] & laps["next_out"] & inside]
    stayers = laps[~laps["pit_in"] & ~laps["pit_out"] & ~laps["next_out"]]
    keys = ["season", "round", "window_cond"]
    ref = {k: (g["window_start_s"].to_numpy(), g["window_s"].to_numpy()) for k, g in stayers.groupby(keys)}

    def loss(r):
        start, dur = ref.get((r.season, r.round, r.window_cond), (np.array([]), np.array([])))
        near = np.abs(start - r.window_start_s) <= PIT_REF_WINDOW_S
        return r.window_s - np.median(dur[near]) if near.any() else np.nan
    stops = stops.assign(loss_s=[loss(r) for r in stops.itertuples()], cond=stops["window_cond"],
                         race=stops["season"] * 100 + stops["round"])
    return stops[stops["loss_s"].notna() & (stops["loss_s"] < PIT_LOSS_MAX_S)]


def blend(levels: list[tuple[float | None, int]], typical: float, k: float) -> dict:
    """Shrinkage. levels = [(this track+era value, n), (this track in other eras, n)]; typical = era value.
    Each level gets weight n / (n + k), and the rest goes to the next level down."""
    weights, left = [], 1.0
    for value, n in levels:
        w = left * n / (n + k) if value is not None else 0.0
        weights.append(w)
        left -= w
    total = sum(w * v for w, (v, _) in zip(weights, levels) if w) + left * typical
    return {"value": total, "w_own": round(weights[0], 3), "w_track": round(weights[1], 3),
            "w_era": round(left, 3)}


def blend_plausible(own, other, typical: float, k: float, lo: float, hi: float) -> dict:
    """Blend; if the result is implausible drop this track+era's data, then the track's other eras too."""
    none = (None, 0)
    for step, levels in enumerate(([own, other], [none, other], [none, none])):
        est = blend(levels, typical, k)
        if lo <= est["value"] <= hi or step == 2:
            return {**est, "rejected": step > 0}


def fit_pit_loss(stops: pd.DataFrame, raced: dict) -> dict:
    """{'tracks': {era: {circuit: {GREEN/SC/VSC: estimate}}}, 'era': typical values per era}."""
    def summary(x):
        return (float(x["loss_s"].median()), len(x)) if len(x) else (None, 0)

    def estimate(era, track, cond, typical, lo, hi):
        x = stops[(stops["circuit"] == track) & (stops["cond"] == cond)]
        mine = x[x["era_key"] == era]
        own, other = summary(mine), summary(x[x["era_key"] != era])
        est = blend_plausible(own, other, typical, PIT_SHRINK_STOPS, lo, hi)
        return {**est, "value": round(est["value"], 2), "own": None if own[0] is None else round(own[0], 2),
                "n": own[1], "races": int(mine["race"].nunique()), "n_other": other[1]}

    tracks, era_typical = {}, {}
    for era, circuits in raced.items():
        e = stops[stops["era_key"] == era]
        green = e[e["cond"] == "GREEN"]
        typical = float(green["loss_s"].median())
        era_typical[f"{era}|GREEN"] = {"value": round(typical, 2), "n": len(green), "share": 1.0}
        tracks[era] = {c: {"GREEN": estimate(era, c, "GREEN", typical, *GREEN_LOSS_RANGE_S)} for c in circuits}
        for cond, (lo, hi) in CAUTION_SHARE_RANGE.items():
            x = e[e["cond"] == cond]
            # Era-typical discount, as a share of each track's own green stop (pit lanes differ in length).
            share = float((x["loss_s"] / x["circuit"].map({c: v["GREEN"]["value"] for c, v in tracks[era].items()})).median())
            share = float(np.clip(share, lo, hi))
            era_typical[f"{era}|{cond}"] = {"value": round(share * typical, 2), "n": len(x), "share": round(share, 3)}
            for c in circuits:
                g = tracks[era][c]["GREEN"]["value"]
                tracks[era][c][cond] = estimate(era, c, cond, share * g, lo * g, hi * g)
    return {"tracks": tracks, "era": era_typical}


def fit_overtaking(laps: pd.DataFrame, raced: dict) -> dict:
    """On-track passes per green lap among cars that didn't pit, scaled to a threshold and blended like pit loss."""
    grp = laps.groupby(["season", "round", "driver"])
    laps = laps.assign(
        prev_pos=grp["position"].shift(),
        prev_status=grp["status"].shift(fill_value=""),
        prev_pit=(grp["pit_in"].shift(fill_value=True) | grp["pit_out"].shift(fill_value=True)).astype(bool),
    )
    ok = laps[(laps["lap_number"] >= 3) & (laps["status"] == "1") & (laps["prev_status"] == "1")
              & ~laps["pit_in"] & ~laps["pit_out"] & ~laps["prev_pit"]
              & laps["position"].notna() & laps["prev_pos"].notna()]
    rows = []
    for (season, rnd, _), x in ok.groupby(["season", "round", "lap_number"]):
        if len(x) < 5:
            continue
        a = x["prev_pos"].to_numpy(float)
        b = x["position"].to_numpy(float)
        swaps = int(((a[:, None] < a[None, :]) & (b[:, None] > b[None, :])).sum())
        rows.append((x["era_key"].iloc[0], x["circuit"].iloc[0], season * 100 + rnd, swaps))
    d = pd.DataFrame(rows, columns=["era", "circuit", "race", "passes"])

    # One common scale for all eras, so thresholds can be compared between them.
    lo, hi = np.percentile(d.groupby("circuit")["passes"].mean(), PASS_RATE_PERCENTILES)

    def summary(x):                                   # (threshold, number of dry races)
        if x.empty:
            return None, 0
        easy = float(np.clip((x["passes"].mean() - lo) / (hi - lo), 0, 1))
        return PASS_THRESHOLD_HARD_S - easy * (PASS_THRESHOLD_HARD_S - PASS_THRESHOLD_EASY_S), int(x["race"].nunique())

    tracks, era_typical = {}, {}
    for era, circuits in raced.items():
        own = {c: summary(d[(d["circuit"] == c) & (d["era"] == era)]) for c in circuits}
        typical = float(np.median([v for v, n in own.values() if n]))   # the era's typical track
        era_typical[era] = round(typical, 3)
        tracks[era] = {}
        for c in circuits:
            other = summary(d[(d["circuit"] == c) & (d["era"] != era)])
            est = blend([own[c], other], typical, PASS_SHRINK_RACES)
            tracks[era][c] = {**est, "value": round(est["value"], 3), "rejected": False,
                              "own": None if own[c][0] is None else round(own[c][0], 3),
                              "n": own[c][1], "races": own[c][1], "n_other": other[1]}
    return {"tracks": tracks, "era": era_typical}


def circuits_raced() -> dict:
    """{era: [circuits]}, wet races included."""
    laps = pd.read_parquet(PROCESSED_DIR / "laps.parquet", columns=["era", "circuit"]).drop_duplicates()
    return {e: sorted(set(x)) for e, x in laps["circuit"].groupby(laps["era"].map(era_key))}


def tracks_in_era(params: dict, era: str) -> list[str]:
    """Circuits actually raced in this era."""
    return sorted(params["tracks"][era_key(era)])


def track_info(params: dict, track: str, era: str) -> dict:
    """GREEN / SC / VSC pit loss and PASS threshold. Each has the value used, this track+era's own
    measurement (own, n, races), the weights w_own / w_track (other eras) / w_era, and whether own data
    was rejected as implausible."""
    return params["tracks"][era_key(era)][track]


def pit_loss(params: dict, track: str, era: str, cond: str) -> float:
    return track_info(params, track, era)[cond]["value"]


def fit_caution_lengths() -> dict:
    """Empirical SC and VSC lengths (laps), dry races, no red flags."""
    ev = pd.read_parquet(PROCESSED_DIR / "events.parquet")
    ev = ev[ev["excluded_reason"].isna() | (ev["excluded_reason"] == "starts on lap 1")]
    return {t: sorted(int(x) for x in ev.loc[ev["type"] == t, "length_laps"]) for t in ("SC", "VSC")}


def fit_rival_pit_rates() -> pd.DataFrame:
    dec = pd.read_parquet(PROCESSED_DIR / "decisions.parquet")
    return dec[["event_type", "laps_remaining", "decision"]]


# ---------------------------------------------------------------- fit / load
def fit_all() -> dict:
    laps = _load_laps()
    raced = circuits_raced()
    loss, passing = fit_pit_loss(measure_stops(laps), raced), fit_overtaking(laps, raced)
    params = {
        "degradation": fit_degradation(laps),
        "pit_loss": {"era": loss["era"]},
        "overtaking": {"era": passing["era"]},
        "tracks": {e: {c: {**loss["tracks"][e][c], "PASS": passing["tracks"][e][c]} for c in cs}
                   for e, cs in raced.items()},
        "caution_lengths": fit_caution_lengths(),
        "green_pit_rates": fit_green_pit_rates(laps),
    }
    PARAMS_PATH.write_text(json.dumps(params, indent=1, ensure_ascii=False))
    _CACHE["params"] = params
    return params


_CACHE: dict = {}


def load_params() -> dict:
    if "params" not in _CACHE:
        _CACHE["params"] = json.loads(PARAMS_PATH.read_text()) if PARAMS_PATH.exists() else fit_all()
    return _CACHE["params"]


def historical_pit_share_info(event_type: str, laps_remaining: int, tyre_age: int | None = None) -> dict:
    """Share of drivers who pitted in similar past situations, the sample size, and whether we had to
    fall back to a broader sample. All tracks and eras pooled.

    SC / VSC: share who pitted during past cautions with similar laps remaining.
    GREEN: share of green-flag laps on which a driver pitted, for similar laps remaining
    and tyre age (a per-lap rate, so much lower).
    """
    if event_type == "GREEN":
        return green_pit_rate_info(laps_remaining, tyre_age if tyre_age is not None else 15)
    if "rates" not in _CACHE:
        _CACHE["rates"] = fit_rival_pit_rates()
    d = _CACHE["rates"]
    d = d[d["event_type"] == event_type]
    near = d[(d["laps_remaining"] - laps_remaining).abs() <= SIMILAR_LAPS_WINDOW]
    use = near if len(near) >= SIMILAR_MIN_OBS else d
    return {"share": float((use["decision"] == "PIT").mean()), "n": len(use), "fallback": use is d}


def historical_pit_share(event_type: str, laps_remaining: int, tyre_age: int | None = None) -> float:
    return historical_pit_share_info(event_type, laps_remaining, tyre_age)["share"]


def fit_green_pit_rates(laps: pd.DataFrame) -> dict:
    """Per-lap pit rate under green, by laps remaining and tyre age (5-lap bins)."""
    g = laps[(laps["status"] == "1") & (laps["lap_number"] > 1) & laps["tyre_life"].notna()].copy()
    g["laps_remaining"] = g["race_total_laps"] - g["lap_number"] + 1
    g["lr_bin"] = (g["laps_remaining"] // GREEN_RATE_BIN).astype(int)
    g["age_bin"] = (g["tyre_life"].astype(float) // GREEN_RATE_BIN).astype(int)
    cell = g.groupby(["lr_bin", "age_bin"])["pit_in"].agg(["mean", "size"])
    by_lr = g.groupby("lr_bin")["pit_in"].mean()
    return {"cell": {f"{a}|{b}": [round(float(r["mean"]), 4), int(r["size"])] for (a, b), r in cell.iterrows()},
            "by_laps": {str(k): round(float(v), 4) for k, v in by_lr.items()},
            "overall": round(float(g["pit_in"].mean()), 4)}


def green_pit_rate_info(laps_remaining: int, tyre_age: int) -> dict:
    r = load_params()["green_pit_rates"]
    lr, ab = int(laps_remaining) // GREEN_RATE_BIN, int(tyre_age) // GREEN_RATE_BIN
    hit = r["cell"].get(f"{lr}|{ab}")
    if hit and hit[1] >= GREEN_RATE_MIN_OBS:
        return {"share": hit[0], "n": hit[1], "fallback": False}
    n = sum(v[1] for k, v in r["cell"].items() if k.split("|")[0] == str(lr) or str(lr) not in r["by_laps"])
    return {"share": r["by_laps"].get(str(lr), r["overall"]), "n": n, "fallback": True}


# ---------------------------------------------------------------- 3. simulation
def _deg_coefs(params, era, compound):
    d = params["degradation"]
    k = f"{era_key(era)}|{compound}"
    return d["offset"].get(compound, 0.0), d["slope"].get(k, 0.0), d["quad"].get(k, 0.0)


def _stint_time(laps, offset, slope, quad, age0):
    """Total degradation time for `laps` laps starting at tyre age age0 (ages age0+1..age0+laps)."""
    s1 = laps * age0 + laps * (laps + 1) / 2                       # sum of ages
    s2 = laps * age0 ** 2 + age0 * laps * (laps + 1) + laps * (laps + 1) * (2 * laps + 1) / 6
    return laps * offset + slope * s1 + quad * s2


def simulate(situation: dict, n: int = N_SIMS, params: dict | None = None, seed: int = RANDOM_SEED) -> dict:
    """Play out the rest of the race n times for PIT (this lap) and for STAY.

    situation keys: track, era, event_type ('GREEN' / 'SC' / 'VSC'), laps_remaining, position,
    compound, tyre_age, pit_compound, gap_ahead, gap_behind,
    rival_pit_share (optional; default = historical rate in similar situations),
    two_compounds_used (optional, default True). If False, the two-compound rule bites:
    STAY means a mandatory green-flag stop later, and PIT must fit a different compound.
    Rivals are assumed to be in the same position on the rule as you.
    Optional overrides (used for generic track groups): pit_loss_s, pit_loss_green_s, pass_threshold_s.
    """
    p = params or load_params()
    rng = np.random.default_rng(seed)
    era, track, etype = situation["era"], situation["track"], situation["event_type"]
    field = FIELD_SIZE[era_key(era)]
    pos = int(situation["position"])
    laps_left = int(situation["laps_remaining"])
    share = situation.get("rival_pit_share")
    if share is None or pd.isna(share):
        share = historical_pit_share(etype, laps_left, situation["tyre_age"])
    share = float(share)
    gap_a = situation.get("gap_ahead")
    gap_b = situation.get("gap_behind")
    gap_a = DEFAULT_GAP_S if gap_a is None or pd.isna(gap_a) else float(gap_a)
    gap_b = DEFAULT_GAP_S if gap_b is None or pd.isna(gap_b) else float(gap_b)

    n_ahead = min(PACK_SIZE, pos - 1)
    n_behind = min(PACK_SIZE, field - pos)
    outside_ahead = pos - 1 - n_ahead
    # Column 0 = you; then cars ahead (nearest first), then cars behind.
    start_gap = np.concatenate([[0.0], -gap_a * np.arange(1, n_ahead + 1), gap_b * np.arange(1, n_behind + 1)])
    k = len(start_gap)

    loss_green = situation.get("pit_loss_green_s") or pit_loss(p, track, era, "GREEN")
    loss_now = loss_green if etype == "GREEN" else (situation.get("pit_loss_s") or pit_loss(p, track, era, etype))
    threshold = situation.get("pass_threshold_s") or track_info(p, track, era)["PASS"]["value"]

    # Two-compound rule
    must_change = not situation.get("two_compounds_used", True)
    compound = situation["compound"]
    pit_compound = situation["pit_compound"]
    if must_change and pit_compound == compound:
        pit_compound = MUST_CHANGE_TO[compound]

    # Random draws shared by PIT and STAY (a fair, like-for-like comparison).
    if etype == "GREEN":
        caution_laps = np.zeros(n, dtype=int)
    else:
        caution_laps = np.minimum(rng.choice(np.array(p["caution_lengths"][etype]), n), laps_left)
    racing_laps = (laps_left - caution_laps).astype(float)[:, None]           # (n, 1)
    rival_pits = rng.random((n, k)) < share
    rival_age = np.clip(np.round(situation["tyre_age"] + rng.normal(0, RIVAL_TYRE_AGE_SD_LAPS, (n, k))), 0, None)
    pace = rng.normal(0, CAR_PACE_SD_S, (n, k))
    wear = caution_laps[:, None] if TYRE_WEAR_UNDER_CAUTION else 0

    off_now, slope_now, quad_now = _deg_coefs(p, era, compound)
    off_new, slope_new, quad_new = _deg_coefs(p, era, pit_compound)
    later_stop = _best_later_stop(p, era, loss_green, racing_laps, compound)
    max_laps = int(racing_laps.max())
    lap_idx = np.arange(1, max_laps + 1)[None, None, :]                # (1, 1, laps)
    racing = lap_idx <= racing_laps[:, :, None]                        # laps actually raced

    results = {}
    for option in ("PIT", "STAY"):
        pitted = rival_pits.copy()
        pitted[:, 0] = option == "PIT"
        age = rival_age.copy()
        age[:, 0] = situation["tyre_age"]
        age = np.where(pitted, 0, age + wear)

        # 1) Pit stops reshuffle the order: you drop behind cars within your pit loss.
        offset = start_gap[None, :] + loss_now * pitted
        if etype == "SC":  # field bunches up behind the Safety Car
            rank = offset.argsort(axis=1).argsort(axis=1)
            offset = (rank - rank[:, :1]) * SC_RESTART_GAP_S
        else:              # VSC and green: gaps stay as they are
            offset = offset - offset[:, :1]

        # 2) Each car's lap times for the rest of the race (tyres + pace), with an optional
        #    (or, if a stop is still owed, mandatory) later green-flag stop at its best lap.
        o = np.where(pitted, off_new, off_now)
        s = np.where(pitted, slope_new, slope_now)
        q = np.where(pitted, quad_new, quad_now)
        no_stop = _stint_time(racing_laps, o, s, q, age)
        must_stop = must_change & ~pitted
        one_stop, stop_after, new_c = later_stop(o, s, q, age, must_stop)
        can_stop = np.isfinite(one_stop)
        use_stop = np.where(must_stop, can_stop, can_stop & (one_stop < no_stop) & ALLOW_LATER_GREEN_STOP)
        late_penalty = must_stop & ~can_stop          # no lap left to stop on: pay the stop at the end

        a = age[..., None] + lap_idx                  # tyre age on each lap without a stop
        lap_t = o[..., None] + s[..., None] * a + q[..., None] * a ** 2
        m = stop_after[..., None]
        after = use_stop[..., None] & (lap_idx > m)
        a2 = lap_idx - m                              # age on the new set
        o2, s2, q2 = (np.array(v)[new_c][..., None] for v in later_stop.coefs)
        lap_t = np.where(after, o2 + s2 * a2 + q2 * a2 ** 2, lap_t)
        lap_t = lap_t + np.where(use_stop[..., None] & (lap_idx == m + 1), loss_green, 0)
        last_lap = lap_idx == racing_laps[:, :, None]
        lap_t = lap_t + np.where(late_penalty[..., None] & last_lap, loss_green, 0)
        lap_t = np.where(racing, lap_t + pace[..., None], 0.0)

        # 3) Lap-by-lap passing, you vs each rival: a car gets past once it has closed the gap
        #    AND is faster by the track's threshold on that lap; otherwise it's stuck behind.
        d = offset.copy()                             # rival's time minus yours (<0: rival ahead)
        ahead = d < 0
        for lap in range(max_laps):
            delta = lap_t[:, :, lap] - lap_t[:, :1, lap]          # >0: you were faster this lap
            new_d = d + delta
            you_catch = ahead & (new_d >= 0)
            they_catch = ~ahead & (new_d < 0)
            you_pass = you_catch & (delta > threshold)
            they_pass = they_catch & (-delta > threshold)
            d = np.where(you_catch & ~you_pass, -STUCK_GAP_S, np.where(they_catch & ~they_pass, STUCK_GAP_S, new_d))
            ahead = np.where(you_pass, False, np.where(they_pass, True, ahead))
        ahead[:, 0] = False
        finish = outside_ahead + ahead.sum(axis=1) + 1

        dist = np.bincount(finish, minlength=field + 1)[1:field + 1] / n
        pts = np.array(POINTS + [0] * (field - len(POINTS)))
        results[option] = {
            "distribution": dist,                        # P(finish = 1..field)
            "expected_position": float((dist * np.arange(1, field + 1)).sum()),
            "expected_points": float((dist * pts).sum()),
            "finish": finish,
        }
    results["inputs"] = {"rival_pit_share": share, "pit_loss_s": loss_now,
                         "pit_compound": pit_compound, "two_compounds_used": not must_change,
                         "pit_loss_green_s": loss_green, "pass_threshold_s": threshold, "field": field}
    return results


def _best_later_stop(p, era, loss_green, racing_laps, current_compound):
    """f(o, s, q, age, change) -> (quickest total with ONE extra green stop, laps before the stop,
    index of the compound fitted). Where `change` is True the new compound must differ from
    current_compound. Total is inf where there is no lap left to stop on."""
    m = np.arange(1, max(int(racing_laps.max()), 2))[None, None, :]   # stop after m laps
    L = racing_laps[:, :, None]
    valid = m < L
    rest = np.where(valid, L - m, 0)
    coefs = [_deg_coefs(p, era, c) for c in DEG_COMPOUNDS]
    stint = np.stack([_stint_time(rest, *cf, 0) for cf in coefs])     # (3, n, 1, m)
    allowed_new = np.array([c != current_compound for c in DEG_COMPOUNDS])
    best_any, best_any_c = stint.min(axis=0), stint.argmin(axis=0)
    masked = np.where(allowed_new[:, None, None, None], stint, np.inf)
    best_new, best_new_c = masked.min(axis=0), masked.argmin(axis=0)

    def f(o, s, q, age, change):
        first = _stint_time(m, o[..., None], s[..., None], q[..., None], age[..., None])
        second = np.where(change[..., None], best_new, best_any)
        comp = np.where(change[..., None], best_new_c, best_any_c)
        total = np.where(valid, first + loss_green + second, np.inf)
        j = total.argmin(axis=2)
        best = np.take_along_axis(total, j[..., None], axis=2)[..., 0]
        comp_at = np.take_along_axis(np.broadcast_to(comp, total.shape), j[..., None], axis=2)[..., 0]
        return best, j + 1, comp_at
    f.coefs = list(zip(*coefs))                       # (offsets, slopes, quads) per compound index
    return f


# ---------------------------------------------------------------- 4. profiles
def choose(results: dict, position: int, worst_acceptable: int | None = None,
           stretch_target: int | None = None) -> dict:
    """The call under each risk profile, P(target) per option and the risk premium."""
    field = results["inputs"]["field"]
    floor = min(worst_acceptable or position + PROTECT_MARGIN, field)
    target = max(stretch_target or position - ATTACK_GAIN, 1)

    def p_at_most(option, place):
        return float(results[option]["distribution"][:place].sum())

    def best(score):  # ties -> lower expected position -> STAY
        return max(("STAY", "PIT"), key=lambda o: (round(score(o), 6), -results[o]["expected_position"]))

    calls = {
        "Balanced": best(lambda o: results[o]["expected_points"]),
        "Protect": best(lambda o: p_at_most(o, floor)),
        "Attack": best(lambda o: p_at_most(o, target)),
    }
    ep = {o: results[o]["expected_points"] for o in ("PIT", "STAY")}
    return {
        "calls": calls,
        "protect_floor": floor,
        "attack_target": target,
        "p_protect": {o: p_at_most(o, floor) for o in ("PIT", "STAY")},
        "p_attack": {o: p_at_most(o, target) for o in ("PIT", "STAY")},
        "expected_points": ep,
        "expected_position": {o: results[o]["expected_position"] for o in ("PIT", "STAY")},
        "risk_premium_points": ep[calls["Balanced"]] - ep[calls["Protect"]],
    }


if __name__ == "__main__":
    params = fit_all()
    print(json.dumps({k: v for k, v in params["degradation"].items()}, indent=1))
