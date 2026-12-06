"""Precompute everything the dashboard needs, so the app loads instantly.

    python pipeline/audit.py

Writes to data/processed/:
- audit_decisions.parquet   every historical decision, judged by the model
- audit_aggregates.parquet  agreement / points lost / herding by team, season, era, SC vs VSC
- decision_map.parquet      PIT-or-STAY grid per era x GREEN/SC/VSC x track group x two-compound status
                            (the audit of historical decisions itself covers SC/VSC only)
- track_groups.parquet      which circuits are easy / medium / hard to overtake at, per era

How a call is judged: we simulate the driver's actual situation (rivals pit at the
historical rate for similar situations, i.e. what the team could expect) and take
the Balanced call (most expected points). If they had pitted, we assume the best
allowed compound; actual pitters keep the compound they really fitted.
"""
import sys
import time

import numpy as np
import pandas as pd

import models
from config import PROCESSED_DIR

AUDIT_SIMS = 500                 # simulations per historical decision
GRID_SIMS = 200                  # simulations per decision-map cell (keeps the full run under ~8 min)
GRID_LAPS = range(3, 51)         # laps remaining
GRID_AGES = range(0, 36)         # tyre age
GRID_DEFAULT = dict(position=10, gap_ahead=1.5, gap_behind=1.5, compound="MEDIUM", pit_compound="HARD")
CLEAR_ERROR_POINTS = 0.5         # a disagreement costing >= 0.5 expected points counts as a clear error
TRACK_GROUPS = ["easy", "medium", "hard"]  # to overtake, by tercile of the passing threshold


class Progress:
    def __init__(self, label: str, total: int):
        self.label, self.total, self.start, self.last = label, total, time.time(), -1

    def update(self, done: int):
        pct = int(100 * done / self.total)
        if pct // 5 != self.last // 5 or done == self.total:
            self.last = pct
            el = time.time() - self.start
            eta = el / max(done, 1) * (self.total - done)
            print(f"\r  {self.label}: {pct:3d}% ({done}/{self.total})  {el:4.0f}s elapsed, ~{eta:4.0f}s left",
                  end="" if done < self.total else "\n", flush=True)


# ---------------------------------------------------------------- historical decisions
def next_compounds(dec: pd.DataFrame) -> pd.Series:
    """Compound actually fitted by pitters (first pit-out lap after the caution started)."""
    laps = pd.read_parquet(PROCESSED_DIR / "laps.parquet",
                           columns=["season", "round", "driver", "lap_number", "pit_out", "compound"])
    outs = laps[laps["pit_out"]].merge(
        dec[["event_id", "season", "round", "driver", "start_lap"]], on=["season", "round", "driver"])
    outs = outs[outs["lap_number"] > outs["start_lap"]].sort_values("lap_number")
    first = outs.groupby(["event_id", "driver"])["compound"].first()
    return dec.set_index(["event_id", "driver"]).index.map(first.to_dict()).to_series(index=dec.index)


def judge_decisions() -> pd.DataFrame:
    dec = pd.read_parquet(PROCESSED_DIR / "decisions.parquet")
    dec["fitted_compound"] = next_compounds(dec).where(lambda s: s.isin(models.DEG_COMPOUNDS))
    ok = dec["tyre_age"].notna() & dec["compound"].isin(models.DEG_COMPOUNDS)
    rows, prog = [], Progress("decisions", int(ok.sum()))

    for i, (idx, d) in enumerate(dec[ok].iterrows(), start=1):
        base = dict(track=d["circuit"], era=d["era"], event_type=d["event_type"],
                    laps_remaining=int(d["laps_remaining"]), position=int(d["position"]),
                    compound=d["compound"], tyre_age=int(d["tyre_age"]),
                    gap_ahead=d["gap_ahead_s"], gap_behind=d["gap_behind_s"],
                    two_compounds_used=bool(d["two_compounds_used"]))
        if d["decision"] == "PIT" and pd.notna(d["fitted_compound"]):
            options = [d["fitted_compound"]]
        else:  # best allowed compound if they had pitted
            options = [c for c in models.DEG_COMPOUNDS
                       if d["two_compounds_used"] or c != d["compound"]]
        best = None
        for c in options:
            res = models.simulate({**base, "pit_compound": c}, n=AUDIT_SIMS)
            if best is None or res["PIT"]["expected_points"] > best["PIT"]["expected_points"]:
                best = res
        ch = models.choose(best, int(d["position"]))
        rows.append({
            "idx": idx, "pit_compound_eval": best["inputs"]["pit_compound"],
            "model_call": ch["calls"]["Balanced"], "protect_call": ch["calls"]["Protect"],
            "attack_call": ch["calls"]["Attack"],
            "exp_pos_pit": best["PIT"]["expected_position"], "exp_pos_stay": best["STAY"]["expected_position"],
            "exp_pts_pit": best["PIT"]["expected_points"], "exp_pts_stay": best["STAY"]["expected_points"],
            "rival_pit_share": best["inputs"]["rival_pit_share"],
        })
        prog.update(i)

    out = dec.join(pd.DataFrame(rows).set_index("idx"), how="inner")
    actual_pit = out["decision"] == "PIT"
    rec_pit = out["model_call"] == "PIT"
    out["agree"] = out["decision"] == out["model_call"]
    out["exp_pos_actual"] = np.where(actual_pit, out["exp_pos_pit"], out["exp_pos_stay"])
    out["exp_pos_recommended"] = np.where(rec_pit, out["exp_pos_pit"], out["exp_pos_stay"])
    exp_pts_actual = np.where(actual_pit, out["exp_pts_pit"], out["exp_pts_stay"])
    exp_pts_rec = np.where(rec_pit, out["exp_pts_pit"], out["exp_pts_stay"])
    out["positions_lost"] = np.where(out["agree"], 0.0, out["exp_pos_actual"] - out["exp_pos_recommended"])
    out["points_lost"] = np.where(out["agree"], 0.0, exp_pts_rec - exp_pts_actual)
    out["clear_error"] = out["points_lost"] >= CLEAR_ERROR_POINTS

    # Herding: did they copy the car directly ahead, and was copying wrong?
    has_ahead = out["car_ahead_decision"].notna()
    out["copied_car_ahead"] = (out["decision"] == out["car_ahead_decision"]).where(has_ahead)
    out["herding_error"] = (out["copied_car_ahead"].astype("boolean") & ~out["agree"]).where(has_ahead)
    out["era_short"] = out["era"].map(models.era_key)
    return out


def aggregates(audit: pd.DataFrame) -> pd.DataFrame:
    def metrics(g: pd.DataFrame) -> pd.Series:
        copies = g[g["copied_car_ahead"] == True]  # noqa: E712
        return pd.Series({
            "decisions": len(g),
            "agreement_rate": g["agree"].mean(),
            "actual_pit_share": (g["decision"] == "PIT").mean(),
            "model_pit_share": (g["model_call"] == "PIT").mean(),
            "points_lost_total": g["points_lost"].sum(),
            "points_lost_per_decision": g["points_lost"].mean(),
            "positions_lost_per_decision": g["positions_lost"].mean(),
            "clear_error_rate": g["clear_error"].mean(),
            "copy_rate": g["copied_car_ahead"].astype(float).mean(),
            "herding_error_rate": (~copies["agree"]).mean() if len(copies) else np.nan,
        })
    parts = []
    for dim, col in [("team", "team"), ("season", "season"), ("era", "era_short"), ("event_type", "event_type"),
                     ("all", None)]:
        if col is None:
            t = metrics(audit).to_frame().T.assign(group="all")
        else:
            t = audit.groupby(col).apply(metrics, include_groups=False).reset_index().rename(columns={col: "group"})
        parts.append(t.assign(dimension=dim, group=lambda x: x["group"].astype(str)))
    agg = pd.concat(parts, ignore_index=True)
    return agg[["dimension", "group"] + [c for c in agg.columns if c not in ("dimension", "group")]]


# ---------------------------------------------------------------- decision map
def track_groups(params: dict) -> pd.DataFrame:
    """Easy / medium / hard thirds of the circuits raced in each era."""
    parts = []
    for era, tracks in params["tracks"].items():
        g = pd.DataFrame([(era, c, v["PASS"]["value"], v["PASS"]["w_own"], v["PASS"]["races"]) for c, v in tracks.items()],
                         columns=["era", "circuit", "pass_threshold_s", "w_own", "races"])
        g["track_group"] = pd.qcut(g["pass_threshold_s"].rank(method="first"), 3, labels=TRACK_GROUPS).astype(str)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def decision_map(params: dict, groups: pd.DataFrame) -> pd.DataFrame:
    eras = ["2018-21", "2022-25", "2026"]
    combos = [(e, t, g, used) for e in eras for t in ("GREEN", "SC", "VSC") for g in TRACK_GROUPS
              for used in (False, True)]
    total = len(combos) * len(GRID_LAPS) * len(GRID_AGES)
    prog, done, rows = Progress("decision map", total), 0, []
    for era, etype, group, used in combos:
        members = groups[(groups["era"] == era) & (groups["track_group"] == group)]
        circuits = members["circuit"]
        cond = "GREEN" if etype == "GREEN" else etype
        rep = dict(  # representative track = median of the group's circuits
            pit_loss_s=float(np.median([models.pit_loss(params, c, era, cond) for c in circuits])),
            pit_loss_green_s=float(np.median([models.pit_loss(params, c, era, "GREEN") for c in circuits])),
            pass_threshold_s=float(members["pass_threshold_s"].median()),
        )
        for laps in GRID_LAPS:
            for age in GRID_AGES:
                s = dict(track=f"{group} group", era=era, event_type=etype, laps_remaining=laps,
                         tyre_age=age, two_compounds_used=used, **GRID_DEFAULT, **rep)
                res = models.simulate(s, n=GRID_SIMS, params=params)
                ch = models.choose(res, GRID_DEFAULT["position"])
                rows.append((era, etype, group, used, laps, age, ch["calls"]["Balanced"],
                             res["PIT"]["expected_position"], res["STAY"]["expected_position"],
                             res["PIT"]["expected_points"], res["STAY"]["expected_points"]))
                done += 1
                prog.update(done)
    out = pd.DataFrame(rows, columns=["era", "event_type", "track_group", "two_compounds_used",
                                      "laps_remaining", "tyre_age", "call",
                                      "exp_pos_pit", "exp_pos_stay", "exp_pts_pit", "exp_pts_stay"])
    out["pos_gain_if_pit"] = out["exp_pos_stay"] - out["exp_pos_pit"]   # >0: pitting gains places
    return out


# ---------------------------------------------------------------- headline report
def report(audit: pd.DataFrame, agg: pd.DataFrame, grid: pd.DataFrame):
    print("\n=== Headline numbers ===")
    print(f"Decisions judged: {len(audit)}   agreement with the model: {audit['agree'].mean():.0%}   "
          f"clear errors (>= {CLEAR_ERROR_POINTS} pts): {audit['clear_error'].mean():.0%}")
    a = agg.set_index(["dimension", "group"])
    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 160):
        print("\nPer era:")
        print(a.loc["era", ["decisions", "agreement_rate", "actual_pit_share", "model_pit_share",
                            "points_lost_per_decision", "clear_error_rate"]].to_string())
        print("\nSC vs VSC:")
        print(a.loc["event_type", ["decisions", "agreement_rate", "actual_pit_share", "model_pit_share",
                                   "points_lost_per_decision"]].to_string())
        print("\nPoints lost per season (expected points, all drivers):")
        print(a.loc["season", ["decisions", "agreement_rate", "points_lost_total", "points_lost_per_decision"]]
              .to_string())
        h = a.loc[("all", "all")]
        print(f"\nHerding: {h['copy_rate']:.0%} copied the car ahead; the model disagreed with "
              f"{h['herding_error_rate']:.0%} of those copies (vs {1 - audit['agree'].mean():.0%} of all calls)")
        cols = ["season", "event_name", "event_type", "driver", "team", "position", "compound", "tyre_age",
                "laps_remaining", "two_compounds_used", "decision", "model_call", "points_lost", "positions_lost"]
        print("\nWorst 5 calls (most expected points lost):")
        print(audit.nlargest(5, "points_lost")[cols].to_string(index=False))
        print("\nDecision map, share of cells where the model says PIT:")
        print(grid.pivot_table(index=["era", "event_type"], columns=["two_compounds_used", "track_group"],
                               values="call", aggfunc=lambda c: (c == "PIT").mean()).to_string())


def main():
    t0 = time.time()
    params = models.load_params()
    print("Judging historical decisions ...")
    audit = judge_decisions()
    audit.to_parquet(PROCESSED_DIR / "audit_decisions.parquet", index=False)
    agg = aggregates(audit)
    agg.to_parquet(PROCESSED_DIR / "audit_aggregates.parquet", index=False)
    groups = track_groups(params)
    groups.to_parquet(PROCESSED_DIR / "track_groups.parquet", index=False)
    if "--skip-map" in sys.argv and (PROCESSED_DIR / "decision_map.parquet").exists():
        grid = pd.read_parquet(PROCESSED_DIR / "decision_map.parquet")
    else:
        print("Building decision map ...")
        grid = decision_map(params, groups)
        grid.to_parquet(PROCESSED_DIR / "decision_map.parquet", index=False)
    report(audit, agg, grid)
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
