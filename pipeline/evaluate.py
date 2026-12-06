"""Sanity checks and predicted-vs-actual backtest for pipeline/models.py.

    python pipeline/evaluate.py
"""
import numpy as np
import pandas as pd

import models
from config import PROCESSED_DIR

BACKTEST_SIMS = 500  # fewer sims per decision keeps the backtest quick


def show(name: str, situation: dict, expect: str | None = None, **targets) -> dict:
    res = models.simulate(situation)
    ch = models.choose(res, situation["position"], **targets)
    inp = res["inputs"]
    print(f"\n--- {name}")
    print(f"    {situation['event_type']} at {situation['track']}, P{situation['position']}, "
          f"{situation['compound']} age {situation['tyre_age']} -> {situation['pit_compound']}, "
          f"{situation['laps_remaining']} laps left, gaps {situation['gap_ahead']}/{situation['gap_behind']} s, "
          f"two compounds used: {situation.get('two_compounds_used', True)}")
    print(f"    pit loss {inp['pit_loss_s']:.1f} s, pass threshold {inp['pass_threshold_s']:.2f} s/lap, "
          f"rival pit share {inp['rival_pit_share']:.0%}")
    for o in ("PIT", "STAY"):
        print(f"    {o:4}: E[pos] {ch['expected_position'][o]:5.2f}  E[pts] {ch['expected_points'][o]:5.2f}  "
              f"P(<=P{ch['protect_floor']}) {ch['p_protect'][o]:.0%}  P(<=P{ch['attack_target']}) {ch['p_attack'][o]:.0%}")
    print(f"    calls: {ch['calls']}   risk premium {ch['risk_premium_points']:.2f} pts")
    if expect:
        ok = ch["calls"]["Balanced"] == expect
        print(f"    expected {expect}: {'OK' if ok else 'MISMATCH'}")
    return ch


def sanity_checks():
    print("=== Sanity checks ===")
    show("(a) Old hards, 30 laps left, SC at Monza", dict(
        track="Monza", era="2022-25", event_type="SC", laps_remaining=30, position=6,
        compound="HARD", tyre_age=30, pit_compound="MEDIUM", gap_ahead=1.5, gap_behind=1.5,
        two_compounds_used=True), expect="PIT")
    show("(b) Fresh tyres, 5 laps left, SC at Monaco", dict(
        track="Monte Carlo", era="2022-25", event_type="SC", laps_remaining=5, position=5,
        compound="MEDIUM", tyre_age=3, pit_compound="SOFT", gap_ahead=1.5, gap_behind=1.5,
        two_compounds_used=True), expect="STAY")

    show("(d) Green flag: fresh tyres, 30 laps left, no stop owed", dict(
        track="Silverstone", era="2022-25", event_type="GREEN", laps_remaining=30, position=6,
        compound="MEDIUM", tyre_age=3, pit_compound="HARD", gap_ahead=1.5, gap_behind=1.5,
        two_compounds_used=True), expect="STAY")

    # (c) search a small grid for a case where Balanced and Protect disagree
    for track in ("Silverstone", "Catalunya", "Zandvoort", "Suzuka"):
        for etype in ("SC", "VSC"):
            for pos in (3, 5, 8, 10):
                for age in (12, 18, 24):
                    for left in (12, 20, 28):
                        s = dict(track=track, era="2022-25", event_type=etype, laps_remaining=left,
                                 position=pos, compound="MEDIUM", tyre_age=age, pit_compound="HARD",
                                 gap_ahead=2.0, gap_behind=2.0, two_compounds_used=True)
                        res = models.simulate(s)
                        ch = models.choose(res, pos)
                        if ch["calls"]["Balanced"] != ch["calls"]["Protect"]:
                            return show("(c) Balanced vs Protect disagree", s)
    print("\n--- (c) no disagreement found on the search grid")


def next_compound(laps: pd.DataFrame, dec: pd.DataFrame) -> pd.Series:
    """Compound fitted at the stop during the event (for pitters)."""
    out = []
    for _, d in dec.iterrows():
        x = laps[(laps["season"] == d["season"]) & (laps["round"] == d["round"]) & (laps["driver"] == d["driver"])
                 & (laps["lap_number"] > d["start_lap"]) & laps["pit_out"]]
        out.append(x["compound"].iloc[0] if len(x) else None)
    return pd.Series(out, index=dec.index)


def backtest():
    print("\n=== Predicted vs actual position change (finishers only) ===")
    dec = pd.read_parquet(PROCESSED_DIR / "decisions.parquet")
    laps = pd.read_parquet(PROCESSED_DIR / "laps.parquet", columns=[
        "season", "round", "driver", "lap_number", "pit_out", "compound"])
    dec = dec[dec["finished"] & dec["tyre_age"].notna() & dec["compound"].isin(models.DEG_COMPOUNDS)].copy()

    # Re-rank start and finish among cars that finished, so retirements ahead don't count as gains.
    dec["start_rank"] = dec.groupby("event_id")["position"].rank(method="first")
    dec["final_rank"] = dec.groupby("event_id")["final_position"].rank(method="first")
    dec["actual_change"] = dec["final_rank"] - dec["start_rank"]  # + = lost places

    # Rivals: use the actual pit share in that event (excluding this driver).
    n_ev = dec.groupby("event_id")["decision"].transform("size")
    pits = dec.groupby("event_id")["decision"].transform(lambda s: (s == "PIT").sum())
    dec["rival_share"] = (pits - (dec["decision"] == "PIT")) / (n_ev - 1)

    pitters = dec["decision"] == "PIT"
    dec.loc[pitters, "pit_compound"] = next_compound(laps, dec[pitters])
    dec["pit_compound"] = dec["pit_compound"].where(dec["pit_compound"].isin(models.DEG_COMPOUNDS), "MEDIUM")

    preds = []
    for _, d in dec.iterrows():
        s = dict(track=d["circuit"], era=d["era"], event_type=d["event_type"],
                 laps_remaining=int(d["laps_remaining"]), position=int(d["start_rank"]),
                 compound=d["compound"], tyre_age=int(d["tyre_age"]), pit_compound=d["pit_compound"],
                 gap_ahead=d["gap_ahead_s"], gap_behind=d["gap_behind_s"], rival_pit_share=d["rival_share"],
                 two_compounds_used=bool(d["two_compounds_used"]))
        res = models.simulate(s, n=BACKTEST_SIMS)
        preds.append((res[d["decision"]]["expected_position"] - d["start_rank"],
                      res["PIT"]["expected_points"] - res["STAY"]["expected_points"]))
    dec["pred_change"], dec["pit_minus_stay_pts"] = zip(*preds)

    def summary(g):
        return pd.Series({
            "n": len(g),
            "pred_mean": g["pred_change"].mean(),
            "actual_mean": g["actual_change"].mean(),
            "MAE": (g["pred_change"] - g["actual_change"]).abs().mean(),
            "corr": g["pred_change"].corr(g["actual_change"]),
        })
    table = dec.groupby([dec["era"].map(models.era_key), "decision"]).apply(summary, include_groups=False)
    with pd.option_context("display.float_format", "{:.2f}".format):
        print("(positive = places lost)")
        print(table.to_string())
        print("\nAll:", summary(dec).round(2).to_dict())
    # Did teams follow the model's Balanced call?
    dec["model_call"] = np.where(dec["pit_minus_stay_pts"] > 0, "PIT", "STAY")
    agree = (dec["model_call"] == dec["decision"]).mean()
    print(f"\nTeams' actual call matched the model's Balanced call in {agree:.0%} of decisions")
    dec.to_parquet(PROCESSED_DIR / "backtest.parquet", index=False)
    return dec


if __name__ == "__main__":
    sanity_checks()
    backtest()
