"""F1 pit strategy under Safety Cars: Streamlit dashboard.

Start it with:  .venv/bin/streamlit run app.py
Data comes from data/processed/ (build it with pipeline/run_all.py and pipeline/audit.py).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "pipeline"))
import models  # noqa: E402
from config import PROCESSED_DIR  # noqa: E402

st.set_page_config(page_title="F1 Safety Car Pit Strategy", page_icon="🏁", layout="wide")

# ---------------------------------------------------------------- look & feel
PIT_COLOUR = "#D7263D"
STAY_COLOUR = "#1B6CA8"
CALL_COLOUR = {"PIT": PIT_COLOUR, "STAY": STAY_COLOUR}
CALL_LABEL = {"PIT": "PIT", "STAY": "STAY OUT"}
COMPOUND_COLOUR = {"SOFT": "#E10600", "MEDIUM": "#E6B800", "HARD": "#8A8A8A"}
ERAS = ["2018-21", "2022-25", "2026"]
CONDITIONS = ["GREEN", "SC", "VSC"]
COND_LABEL = {"GREEN": "Green flag", "SC": "Safety Car (SC)", "VSC": "Virtual Safety Car (VSC)"}
COND_SHORT = {"GREEN": "Green flag", "SC": "Safety Car", "VSC": "VSC"}
COND_COLOUR = {"GREEN": "#2E7D32", "SC": "#E6B800", "VSC": "#FF8C00"}
COND_HELP = ("**Green flag**: normal racing; a stop costs the full pit-lane time (~20-25 s). "
             "**Safety Car (SC)**: a safety car leads the field slowly and the cars bunch up, so a stop costs "
             "less (~15-20 s). **Virtual Safety Car (VSC)**: everyone must slow to a set speed but keeps "
             "their gaps; a stop is cheaper than under green, and gaps don't close up.")
# Headline findings for the class, from the full audit (all seasons; sidebar filters don't apply).
# Update by hand after re-running pipeline/audit.py. ⚠️ marks findings that rest on a small sample.
KEY_FINDINGS_TITLE = "🔑 **Key findings** (always all 2,480 SC/VSC calls, 2018–2026; the filters don't change this box)"
KEY_FINDINGS = """
1. **Teams make the model's call 71% of the time, and no era clearly stands out.** 73% in 2018–21 and 70% in both 2022–25
   and 2026; by season it ranges from 83% (2019) to 66% (2022).
   **Ferrari lose the most, but not by a clear margin:** 1.14 expected points per call (282 in total), statistically level with
   McLaren (0.94) and Mercedes (0.87). Williams lose 0.18, but cars at the back have few points to lose.
   *⚠️ A third of Ferrari's total (99 points) comes from the single 2026 season, and the model gives every car the same pace.*
2. **The mandatory stop is where points are lost.** 68% of all points lost come from cars that hadn't yet used two tyre types.
   If such a car gets a Safety Car, the model says PIT 87% of the time; teams do it 60% of the time.
   With the mandatory stop already done, the model mostly stays out (81% under SC, 94% under VSC).
3. **VSC stops are the weak spot.** Only 49% of them match the model, against 80% of VSC stay-outs. *⚠️ Only 235 VSC stops.*
   Full Safety Cars are the harder call overall: 67% agreement, against 74% under VSC.
   **Most drivers follow the car ahead** (76%). They match the model more often (75% vs 58%), but the difference in points
   lost (0.55 vs 0.65 per call) is within noise.
4. **A Safety Car can flip the call, mostly because the field bunches up.** Take Barcelona in 2022–25: P6, 15 laps
   left, 25-lap-old mediums. Under green, a stop costs 23 s and the call is STAY (3.5 points if you pit, 8.2 if you stay).
   Under SC it costs 17 s, the field closes up, and the call flips to PIT (9.6 vs 6.9). A VSC stop costs about the
   same (18 s), but the gaps stay, so the call stays STAY. *One scenario: with 20-lap-old tyres, SC is a narrow STAY.*
5. **Playing safe has a price.** Protect and Balanced disagree in 9% of real decisions, and playing safe then costs
   1.3 expected points on average. Example: Silverstone 2022–25, SC, P5, 28 laps left, 18-lap-old mediums. Balanced says
   STAY (11.3 vs 9.7 points); Protect says PIT, for a 99% instead of 94% chance of finishing P8 or better.
   The risk premium is **about 1.5 expected points**.

**How solid are these?** Fixes to the model and data have moved some headlines, so treat small differences with care:
- *Passing simulated lap by lap:* the model went from pitting less often than teams to more often (now 36% vs 31%).
  So "teams are too cautious" depends on how passing is modelled.
- *78 wrongly recorded decisions removed:* some drivers had pitted just before the caution but were logged as staying out on
  old tyres (e.g. Leclerc, Australia 2022), and the feed missed some tyre changes (e.g. China 2018). Points lost fell 11%, and
  "under a Safety Car, staying out is the riskier call" no longer holds.
- *A "worst call" isn't always wrong:* Verstappen's stop in Canada 2022 tops the list, yet he won. The model
  doesn't know he had the fastest car.
"""
# Friendlier names where the timing feed's short name is unclear
TRACK_LABEL = {"Catalunya": "Barcelona (Catalunya)", "Madring": "Madrid (Madring)", "Sepang": "Sepang (Malaysia)",
               "Yas Marina Circuit": "Yas Marina (Abu Dhabi)", "Sakhir": "Sakhir (Bahrain)",
               "Sakhir Outer Track": "Sakhir Outer Track (2020)", "Monte Carlo": "Monaco (Monte Carlo)",
               "Algarve International Circuit": "Algarve (Portimão)"}
OWN_DATA_MIN = 0.5  # orange badge if less than half of a value comes from this track in this era
ERA_LABEL = {"2018-21": "2018-21 · high downforce, 13-inch tyres",
             "2022-25": "2022-25 · ground effect, 18-inch tyres",
             "2026": "2026 · new regulations"}
ERA_SPAN = {"2018-21": (2017.5, 2021.5), "2022-25": (2021.5, 2025.5), "2026": (2025.5, 2026.5)}
ERA_COLOUR = {"2018-21": "#7B61C9", "2022-25": "#1E78DC", "2026": "#28AA5A"}
ERA_SHADE = {"2018-21": "rgba(120, 90, 200, 0.08)", "2022-25": "rgba(30, 120, 220, 0.08)",
             "2026": "rgba(40, 170, 90, 0.10)"}
# One colour per team name; teams in the same lineage get related hues.
TEAM_COLOURS = {
    "Mercedes": "#00A19C", "Red Bull Racing": "#3671C6", "Ferrari": "#E8002D", "McLaren": "#FF8000",
    "Aston Martin": "#229971", "Racing Point": "#F596C8", "Force India": "#F06BB0",
    "Alpine": "#0093CC", "Renault": "#E6B800", "Williams": "#37BEDD",
    "Toro Rosso": "#4A6FE3", "AlphaTauri": "#5C7FE8", "RB": "#6692FF", "Racing Bulls": "#7BA3FF",
    "Sauber": "#2DBE2D", "Alfa Romeo Racing": "#A50F2D", "Alfa Romeo": "#B5172F", "Kick Sauber": "#3CCF3C",
    "Audi": "#4D4D4D", "Haas F1 Team": "#9AA0A6", "Cadillac": "#B8860B",
}

st.markdown("""
<style>
html { font-size: 18px; }
.block-container { padding-top: 2.2rem; max-width: 1500px; }
h1 { font-size: 2.2rem !important; }
.stTabs [data-baseweb="tab"] p { font-size: 1.1rem; font-weight: 600; }
[data-testid="stMetricValue"] { font-size: 2.1rem; }
[data-testid="stCaptionContainer"] { font-size: 0.95rem; }
.call-card { border-radius: 18px; padding: 1.1rem 1.4rem; color: white; text-align: center; }
.call-card .big { font-size: 3.6rem; font-weight: 800; letter-spacing: 0.04em; line-height: 1.1; }
.call-card .sub { font-size: 1.05rem; opacity: 0.95; }
/* Equal-sized boxes: cards in a row stretch together, min-height matches the rows, text shrinks on narrow windows */
.card-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.8rem; margin-bottom: 1rem;
            container-type: inline-size; }
.mini-card { border-radius: 12px; padding: 0.9rem 0.3rem; text-align: center; border: 2px solid; box-sizing: border-box;
             min-height: 10.5rem; }
.mini-card .label { font-size: min(0.95rem, 3cqw); color: #444; }
.mini-card .call { font-size: min(1.6rem, 5.2cqw); font-weight: 800; }
.mini-card .note { font-size: min(0.85rem, 2.8cqw); color: #555; }
@media (max-width: 640px) {
  .card-row { grid-template-columns: 1fr; }
  .mini-card .label, .mini-card .note { font-size: 0.9rem; }
  .mini-card .call { font-size: 1.6rem; }
}
.sentence { font-size: 1.2rem; background: #F4F6F8; border-left: 6px solid #555;
            padding: 0.8rem 1rem; border-radius: 6px; margin: 0.4rem 0 1rem 0; }
</style>""", unsafe_allow_html=True)

pio.templates["f1"] = go.layout.Template(layout=dict(
    font=dict(size=16, family="Helvetica Neue, Arial, sans-serif", color="#222"),
    title=dict(font=dict(size=20)), legend=dict(font=dict(size=15)),
    margin=dict(l=60, r=30, t=60, b=50), hoverlabel=dict(font_size=15)))
pio.templates.default = "plotly_white+f1"


def show(fig: go.Figure, caption: str, height: int | None = None):
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, theme=None)
    st.caption(caption)


def card_row(cards: list[tuple[str, str, str, list[str]]]):
    """A row of equal-sized boxes; each card is (border colour, label, call, notes)."""
    st.markdown('<div class="card-row">' + "".join(
        f'<div class="mini-card" style="border-color:{border}"><div class="label">{label}</div>'
        f'<div class="call" style="color:{CALL_COLOUR[call]}">{CALL_LABEL[call]}</div>'
        + "".join(f'<div class="note">{n}</div>' for n in notes) + "</div>"
        for border, label, call, notes in cards) + "</div>", unsafe_allow_html=True)


def team_colour(team: str) -> str:
    return TEAM_COLOURS.get(team, "#777777")


def pct(x: float) -> str:
    return "–" if pd.isna(x) else f"{x:.0%}"


# ---------------------------------------------------------------- data
def version(name: str) -> int:
    """File timestamp: part of every cache key, so updated data files replace cached ones."""
    return (PROCESSED_DIR / name).stat().st_mtime_ns


@st.cache_data
def _load(name: str, columns: tuple | None, ver: int) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / name, columns=list(columns) if columns else None)


def load(name: str, columns: tuple | None = None) -> pd.DataFrame:
    return _load(name, columns, version(name))


@st.cache_resource
def _params(ver: tuple) -> dict:
    models._CACHE.clear()
    return models.load_params()


def model_version() -> tuple[int, int]:
    """The simulator also reads decisions.parquet (how often rivals pit), so both files count."""
    return version("model_params.json"), version("decisions.parquet")


def params() -> dict:
    return _params(model_version())


@st.cache_data(show_spinner=False)
def _run_sim(situation: tuple, ver: tuple) -> dict:
    return models.simulate(dict(situation), params=params())


def run_sim(situation: tuple) -> dict:
    return _run_sim(situation, model_version())


def track_label(track: str) -> str:
    return TRACK_LABEL.get(track, track)


audit = load("audit_decisions.parquet")
audit["era_short"] = audit["era"].map(models.era_key)
events = load("events.parquet")
events["era_short"] = events["era"].map(models.era_key)
decisions = load("decisions.parquet")
decisions["era_short"] = decisions["era"].map(models.era_key)
grid = load("decision_map.parquet")
groups = load("track_groups.parquet")
P = params()

# ---------------------------------------------------------------- sidebar
COND_FILTER = {"Both": "SC + VSC", "SC": "SC", "VSC": "VSC"}
st.sidebar.title("🏁 Filters")
st.sidebar.caption("✅ **Filters apply to:** Race Replay, Decision Audit and Tyres, Tracks & Eras.\n\n"
                   "🚫 **No effect on:** Pit Wall and Decision Map (they have their own inputs).")
f_era = st.sidebar.selectbox("Era", ["All"] + ERAS, format_func=lambda e: "All eras" if e == "All" else e)
f_type = st.sidebar.radio("Condition", list(COND_FILTER), horizontal=True, format_func=COND_FILTER.get,
                          help="SC = Safety Car, VSC = Virtual Safety Car")
st.sidebar.markdown("---")
st.sidebar.caption("Data: FastF1 via TracingInsights · 2018-2026 · dry races only")
eras_shown = ERAS if f_era == "All" else [f_era]
types_shown = ["SC", "VSC"] if f_type == "Both" else [f_type]
filter_text = f"{'all eras' if f_era == 'All' else f_era}, {COND_FILTER[f_type]}"
NO_DATA = f"Nothing to show for this combination ({filter_text}). Try another era or condition in the sidebar."


def apply_filters(df: pd.DataFrame, type_col: str = "event_type") -> pd.DataFrame:
    return df[df["era_short"].isin(eras_shown) & df[type_col].isin(types_shown)]


def n_races(df: pd.DataFrame) -> int:
    return len(df[["season", "round"]].drop_duplicates())


def count(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


audit_f = apply_filters(audit)
SHOWING = f"**Showing {count(len(audit_f), 'decision')} from {count(n_races(audit_f), 'race')}** ({filter_text})"

# ---------------------------------------------------------------- header
st.title("F1 pit strategy under Safety Cars")
st.markdown("When a **Safety Car** or **Virtual Safety Car** comes out, should a team **pit** or **stay out**, "
            "and how often do real teams get it wrong?")

tabs = st.tabs(["🎧 Pit Wall", "🗺️ Decision Map", "🔁 Race Replay", "🔍 Decision Audit",
                "🛞 Tyres, Tracks & Eras", "ℹ️ About the Model"])

# ================================================================ 1. PIT WALL
PW_DEFAULTS = dict(pw_track="Catalunya", pw_era="2022-25", pw_type="SC", pw_laps=15, pw_pos=6,
                   pw_comp="MEDIUM", pw_age=25, pw_fit="HARD", pw_gap_a=2.5, pw_gap_b=2.5,
                   pw_hist=True, pw_share=0.5, pw_used=True, pw_profile="Balanced",
                   pw_floor=9, pw_target=4)
for k, v in PW_DEFAULTS.items():
    st.session_state.setdefault(k, v)


def preset_finale():
    st.session_state.update(
        pw_track="Yas Marina Circuit", pw_era="2026", pw_type="SC", pw_laps=8, pw_pos=4,
        pw_comp="MEDIUM", pw_age=20, pw_fit="SOFT", pw_gap_a=5.0, pw_gap_b=3.0,
        pw_hist=True, pw_used=True, pw_profile="Protect", pw_floor=4, pw_target=2)


def reset_defaults():
    st.session_state.update(PW_DEFAULTS)


def data_panel(sit: dict, res: dict):
    """'What data is this based on?': every number behind the recommendation, and where it comes from."""
    era, cond, inp = sit["era"], sit["event_type"], res["inputs"]
    info = models.track_info(P, sit["track"], era)
    deg = P["degradation"]
    plural = lambda n, word: f"{n:,} {word}{'' if n == 1 else 's'}"  # noqa: E731
    fallbacks, rejected, rows = [], [], []

    def sources(v: dict) -> str:
        parts = [(v["w_own"], "this track, this era"), (v["w_track"], "this track, other eras"),
                 (v["w_era"], "era typical")]
        return ("" if v["w_own"] >= OWN_DATA_MIN else "⚠️ ") + "; ".join(f"{w:.0%} {s}" for w, s in parts if w >= 0.01)

    def own_data(v: dict, unit: str, fmt: str) -> str:
        if not v["n"]:
            return f"No {unit}s of its own in this era."
        return f"Based on {plural(v['n'], unit)}, {v['w_own']:.0%} weight on own data (measured {v['own']:{fmt}})."

    for c in CONDITIONS:
        v = info[c]
        if v["rejected"]:
            rejected.append(f"{COND_SHORT[c]} pit loss")
        if v["w_own"] < OWN_DATA_MIN:
            fallbacks.append(f"{COND_SHORT[c]} pit loss")
        rows.append((f"Pit stop cost, {COND_SHORT[c]}", f"{v['value']:.1f} s", sources(v),
                     own_data(v, "stop", ".1f") + (" 🛑 Implausible, so not used." if v["rejected"] else "")))
    v = info["PASS"]
    if v["w_own"] < OWN_DATA_MIN:
        fallbacks.append("passing threshold")
    rows.append(("Passing threshold", f"{v['value']:.2f} s/lap", sources(v),
                 "How much faster you must be on a lap to overtake. " + own_data(v, "dry race", ".2f")))

    for label, comp in (("Current tyre", sit["compound"]), ("New tyre", inp["pit_compound"])):
        off, slope, _ = models._deg_coefs(P, era, comp)
        rows.append((f"{label}: {comp.title()}", f"+{slope:.3f} s per lap of age", "this era, all tracks",
                     f"Plus a fixed {off:.2f} s per lap versus a fresh soft (one offset per compound for all eras). "
                     f"Wear and offsets are fitted together on {deg['n_laps']:,} clean laps."))

    if cond == "GREEN":
        rows.append(("Caution length", "none", "–", "Green flag: no caution laps."))
    else:
        ln = np.array(P["caution_lengths"][cond])
        rows.append(("Caution length", f"typically {np.median(ln):.0f} laps", "all tracks, all eras",
                     f"Each simulated race draws one of {len(ln)} real {cond} lengths ({ln.min()}-{ln.max()} laps)."))

    if sit["rival_pit_share"] is not None:
        rows.append(("Rivals who pit", f"{inp['rival_pit_share']:.0%}", "your setting", "Set with the slider."))
    else:
        h = models.historical_pit_share_info(cond, sit["laps_remaining"], sit["tyre_age"])
        if h["fallback"]:
            fallbacks.append("rival pit share")
        what = "green-flag laps" if cond == "GREEN" else f"past {cond} decisions"
        like = ("a broader sample, as too few were similar" if h["fallback"] else
                "similar laps left and tyre age" if cond == "GREEN" else
                f"within {models.SIMILAR_LAPS_WINDOW} laps of yours to go")
        rows.append(("Rivals who pit", f"{h['share']:.1%}" if cond == "GREEN" else f"{h['share']:.0%}",
                     ("⚠️ " if h["fallback"] else "") + "all tracks, all eras", f"From {h['n']:,} {what} ({like})."))
    rows.append(("Simulation runs", f"{models.N_SIMS:,} per option", "–",
                 f"{models.N_SIMS:,} simulated races if you pit and the same {models.N_SIMS:,} if you stay out."))

    if fallbacks:
        st.badge(f"Mostly fallback data: {', '.join(fallbacks)}", icon="⚠️", color="orange")
    if rejected:
        st.badge(f"Own data implausible, not used: {', '.join(rejected)}", icon="🛑", color="red")
    with st.expander("What data is this based on?"):
        if fallbacks:
            st.warning("⚠️ marks values where less than half the weight comes from this track in this era. The rest comes "
                       "from the same track in other eras and from the era's typical value.")
        else:
            st.success("Every track value comes mostly from this track in this era.")
        table = "| What | Value used | Where it comes from | Details |\n|---|---|---|---|\n"
        st.markdown(table + "\n".join("| " + " | ".join(r) + " |" for r in rows))
        st.caption(f"The more data a track has, the more it counts: weight on own data = n / (n + {models.PIT_SHRINK_STOPS}) "
                   f"for n stops, or n / (n + {models.PASS_SHRINK_RACES}) for n dry races. Stops are timed around the pit lane "
                   "only, against cars that passed the same spot within 20 s. Dry races only.")


with tabs[0]:
    left, right = st.columns([1, 1.9], gap="large")
    with left:
        st.subheader("The situation")
        st.button("🏆 Season finale: protect the result", on_click=preset_finale, type="primary", width="stretch",
                  help="Abu Dhabi, Safety Car, 8 laps to go, P4 on old mediums: hold P4 for the championship")
        st.button("↺ Reset to the default example", on_click=reset_defaults, type="tertiary")
        st.selectbox("Era", ERAS, key="pw_era", format_func=lambda e: ERA_LABEL[e])
        era_tracks = sorted(models.tracks_in_era(P, st.session_state.pw_era), key=track_label)
        dropped = None
        if st.session_state.pw_track not in era_tracks:
            dropped = st.session_state.pw_track
            st.session_state.pw_track = PW_DEFAULTS["pw_track"]  # raced in every era
        st.selectbox("Track", era_tracks, key="pw_track", format_func=track_label,
                     help="Only circuits raced in the selected era")
        if dropped:
            st.caption(f"No {st.session_state.pw_era} race at {track_label(dropped)} in the data, "
                       f"so the track was reset to {track_label(st.session_state.pw_track)}.")
        st.radio("Track condition", CONDITIONS, key="pw_type", horizontal=True, format_func=COND_LABEL.get,
                 help=COND_HELP)
        field = models.FIELD_SIZE[st.session_state.pw_era]
        if st.session_state.pw_pos > field:
            st.session_state.pw_pos = field
        c1, c2 = st.columns(2)
        c1.number_input("Laps remaining", 1, 70, key="pw_laps")
        c2.number_input("Current position", 1, field, key="pw_pos")
        c1, c2 = st.columns(2)
        c1.selectbox("Current tyre", models.DEG_COMPOUNDS, key="pw_comp")
        c2.number_input("Tyre age (laps)", 0, 60, key="pw_age")
        st.selectbox("Tyre to fit if pitting", models.DEG_COMPOUNDS, key="pw_fit")
        c1, c2 = st.columns(2)
        c1.number_input("Gap to car ahead (s)", 0.0, 60.0, step=0.5, key="pw_gap_a")
        c2.number_input("Gap to car behind (s)", 0.0, 60.0, step=0.5, key="pw_gap_b")
        st.checkbox("Already used two dry compounds", key="pw_used",
                    help="F1 rules: in a dry race every driver must run at least two different dry compounds.")
        hist_share = models.historical_pit_share(st.session_state.pw_type, st.session_state.pw_laps,
                                                 st.session_state.pw_age)
        st.checkbox(f"Rivals pit at the historical rate ({hist_share:.0%})", key="pw_hist")
        st.slider("Share of rivals who pit", 0.0, 1.0, step=0.05, key="pw_share",
                  disabled=st.session_state.pw_hist)
        st.subheader("Strategy profile")
        st.radio("Profile", ["Protect", "Balanced", "Attack"], key="pw_profile", horizontal=True,
                 label_visibility="collapsed")
        if st.session_state.pw_profile == "Protect":
            st.number_input("Worst acceptable finish (P)", 1, field, key="pw_floor")
        elif st.session_state.pw_profile == "Attack":
            st.number_input("Stretch target (P)", 1, field, key="pw_target")
        if not st.session_state.pw_used and st.session_state.pw_fit == st.session_state.pw_comp:
            st.warning(f"You still owe a stop on a different compound, so the model fits "
                       f"{models.MUST_CHANGE_TO[st.session_state.pw_comp]} instead.")

    ss = st.session_state
    situation = dict(track=ss.pw_track, era=ss.pw_era, event_type=ss.pw_type, laps_remaining=int(ss.pw_laps),
                     position=int(ss.pw_pos), compound=ss.pw_comp, tyre_age=int(ss.pw_age),
                     pit_compound=ss.pw_fit, gap_ahead=float(ss.pw_gap_a), gap_behind=float(ss.pw_gap_b),
                     rival_pit_share=None if ss.pw_hist else float(ss.pw_share),
                     two_compounds_used=bool(ss.pw_used))
    res = run_sim(tuple(situation.items()))
    floor = int(ss.pw_floor) if ss.pw_profile == "Protect" else None
    target = int(ss.pw_target) if ss.pw_profile == "Attack" else None
    ch = models.choose(res, int(ss.pw_pos), worst_acceptable=floor, stretch_target=target)
    call = ch["calls"][ss.pw_profile]
    zone = {"Protect": ch["protect_floor"], "Attack": ch["attack_target"], "Balanced": 10}[ss.pw_profile]
    zone_text = {"Protect": f"finish P{zone} or better", "Attack": f"reach P{zone} or better",
                 "Balanced": "score the most points"}[ss.pw_profile]

    with right:
        st.markdown(f"""<div class="call-card" style="background:{CALL_COLOUR[call]}">
            <div class="sub">{ss.pw_profile} profile · aim: {zone_text}</div>
            <div class="big">{CALL_LABEL[call]}</div>
            <div class="sub">{COND_SHORT[ss.pw_type]} at {track_label(ss.pw_track)} · P{ss.pw_pos} · {ss.pw_comp.title()} ({ss.pw_age} laps)
            · {ss.pw_laps} laps to go</div></div>""", unsafe_allow_html=True)
        st.write("")
        notes = {"Protect": f"best chance of P{ch['protect_floor']} or better",
                 "Balanced": "most expected points",
                 "Attack": f"best chance of P{ch['attack_target']} or better"}
        card_row([(CALL_COLOUR[c], prof, c, [notes[prof]]) for prof, c in
                  ((prof, ch["calls"][prof]) for prof in ("Protect", "Balanced", "Attack"))])

        data_panel(situation, res)

        p_zone = {o: float(res[o]["distribution"][:zone].sum()) for o in ("PIT", "STAY")}
        m = st.columns(4)
        m[0].metric("Points if PIT", f"{ch['expected_points']['PIT']:.1f}", help="Expected championship points")
        m[1].metric("Points if STAY", f"{ch['expected_points']['STAY']:.1f}", help="Expected championship points")
        zl = "top 10" if ss.pw_profile == "Balanced" else f"≤P{zone}"
        m[2].metric(f"P({zl}) if PIT", pct(p_zone["PIT"]), help="Chance of hitting the target")
        m[3].metric(f"P({zl}) if STAY", pct(p_zone["STAY"]), help="Chance of hitting the target")

        bal, prot = ch["calls"]["Balanced"], ch["calls"]["Protect"]
        if bal != prot:
            rp = ch["risk_premium_points"]
            rp_txt = f"{rp:.1f}" if rp >= 0.1 else f"{rp:.2f}"
            sentence = (f"Playing it safe costs <b>{rp_txt} expected points</b> but raises the "
                        f"chance of finishing <b>P{ch['protect_floor']} or better</b> from "
                        f"<b>{ch['p_protect'][bal]:.0%}</b> to <b>{ch['p_protect'][prot]:.0%}</b>.")
        else:
            sentence = (f"Here the safe call and the points-maximising call agree (<b>{CALL_LABEL[bal]}</b>), "
                        f"so playing it safe costs nothing: P{ch['protect_floor']} or better is "
                        f"<b>{ch['p_protect'][bal]:.0%}</b> likely.")
        st.markdown(f'<div class="sentence">{sentence}</div>', unsafe_allow_html=True)

        fieldn = res["inputs"]["field"]
        x = np.arange(1, fieldn + 1)
        fig = go.Figure()
        fig.add_vrect(x0=0.5, x1=zone + 0.5, fillcolor="rgba(40,170,90,0.12)", line_width=0,
                      annotation_text="target zone", annotation_position="top left")
        for o in ("STAY", "PIT"):
            fig.add_bar(x=x, y=res[o]["distribution"], name=CALL_LABEL[o], marker_color=CALL_COLOUR[o],
                        opacity=0.7, hovertemplate="P%{x}: %{y:.0%}<extra>" + CALL_LABEL[o] + "</extra>")
        fig.update_layout(barmode="overlay", title="Where you finish: PIT vs STAY OUT (2,000 simulated races)",
                          xaxis=dict(title="Finishing position", dtick=1), yaxis=dict(title="Probability", tickformat=".0%"),
                          legend=dict(x=0.99, y=0.97, xanchor="right", yanchor="top", bgcolor="rgba(255,255,255,0.8)"))
        show(fig, "Each bar is how often you finish in that position across 2,000 simulated races; "
                  "the green band is the result you're aiming for.", height=430)
        # ---- Same situation under Green vs SC vs VSC
        st.markdown("#### Same situation, three track conditions")
        comp = {}
        for cond in CONDITIONS:
            sit = {**situation, "event_type": cond,
                   "rival_pit_share": situation["rival_pit_share"] if cond == ss.pw_type else None}
            r = run_sim(tuple(sit.items()))
            c = models.choose(r, int(ss.pw_pos), worst_acceptable=floor, stretch_target=target)
            comp[cond] = dict(call=c["calls"][ss.pw_profile], loss=r["inputs"]["pit_loss_s"],
                              pts_pit=c["expected_points"]["PIT"], pts_stay=c["expected_points"]["STAY"],
                              share=r["inputs"]["rival_pit_share"])
        names = {"GREEN": "Green flag", "SC": "Safety Car", "VSC": "Virtual Safety Car"}
        card_row([(COND_COLOUR[cond], f"<b>{names[cond]}</b>" + (" ✓" if cond == ss.pw_type else ""), v["call"],
                   [f"pit stop costs <b>{v['loss']:.1f} s</b>", "expected points:",
                    f"PIT {v['pts_pit']:.1f} · STAY {v['pts_stay']:.1f}"]) for cond, v in comp.items()])
        lines = []
        for cond in ("SC", "VSC"):
            saving = comp["GREEN"]["loss"] - comp[cond]["loss"]
            g, c = CALL_LABEL[comp["GREEN"]["call"]], CALL_LABEL[comp[cond]["call"]]
            name = "The Safety Car" if cond == "SC" else "The Virtual Safety Car"
            if g != c:
                lines.append(f"{name} saves <b>~{saving:.0f} s</b> on the stop and <b>flips the call</b> "
                             f"from {g} to {c}.")
            else:
                lines.append(f"{name} saves <b>~{saving:.0f} s</b> on the stop, but the call stays <b>{c}</b>.")
        st.markdown(f'<div class="sentence">{"<br>".join(lines)}</div>', unsafe_allow_html=True)
        st.caption(f"✓ = the condition you selected. Calls use the {ss.pw_profile} profile. Rivals pit at each condition's historical rate "
                   "(under green that's a per-lap rate of a few percent), except the condition you selected, "
                   "which uses your setting.")

# ================================================================ 2. DECISION MAP
with tabs[1]:
    st.subheader("When does pitting pay off?")
    c1, c2, c3, c4 = st.columns(4)
    g_group = c1.selectbox("Track type", ["easy", "medium", "hard"], index=1,
                           format_func=lambda g: f"{g.title()} to overtake")
    g_era = c2.selectbox("Era ", ERAS, index=ERAS.index("2022-25"), format_func=lambda e: ERA_LABEL[e])
    g_type = c3.radio("Track condition ", CONDITIONS, horizontal=True, format_func=COND_SHORT.get,
                      index=CONDITIONS.index("SC"), help=COND_HELP)
    g_used = c4.radio("Two-compound rule", [False, True], horizontal=True,
                      format_func=lambda u: "Rule already met" if u else "Still owes a stop")
    sel = grid[(grid["track_group"] == g_group) & (grid["era"] == g_era) & (grid["event_type"] == g_type)
               & (grid["two_compounds_used"] == g_used)]
    z = sel.pivot(index="laps_remaining", columns="tyre_age", values="pos_gain_if_pit")
    calls = sel.pivot(index="laps_remaining", columns="tyre_age", values="call")
    lim = max(1.0, float(np.nanpercentile(np.abs(z.values), 98)))
    fig = go.Figure(go.Heatmap(
        z=z.values, x=z.columns, y=z.index, customdata=calls.values, zmid=0, zmin=-lim, zmax=lim,
        colorscale=[[0, STAY_COLOUR], [0.5, "#F7F7F7"], [1, PIT_COLOUR]],
        colorbar=dict(title="Places gained<br>by pitting"),
        hovertemplate="%{y} laps left, tyres %{x} laps old<br>Call: %{customdata}<br>"
                      "Pitting gains %{z:.1f} places<extra></extra>"))
    fig.update_layout(title=f"PIT (red) or STAY OUT (blue) · {COND_SHORT[g_type]} · {g_group} track · {ERA_LABEL[g_era]}",
                      xaxis_title="Tyre age (laps)", yaxis_title="Laps remaining")
    show(fig, "Red means pitting gains places on average, blue means staying out is better; the darker the colour, "
              "the bigger the difference (car in P10, 1.5 s gaps, mediums → hards).", height=620)
    pit_share = (sel["call"] == "PIT").mean()
    st.markdown(f"In this setting the model says **PIT in {pit_share:.0%}** of situations. "
                f"{g_era} tracks in the *{g_group}* group: " + ", ".join(sorted(
                    groups.loc[(groups["track_group"] == g_group) & (groups["era"] == g_era), "circuit"].map(track_label)))
                + ".")

# ================================================================ 3. RACE REPLAY
with tabs[2]:
    st.subheader("Replay a race with a Safety Car")
    ev_f = apply_filters(events, type_col="type")
    if ev_f.empty:
        st.info(NO_DATA)
    else:
        unjudged = n_races(ev_f) - n_races(audit_f)
        st.markdown(SHOWING + (f". The list also has {count(unjudged, 'race')} with nothing to judge "
                               "(e.g. wet or red-flagged)." if unjudged else ""))
        c1, c2 = st.columns([1, 3])
        season = c1.selectbox("Season", sorted(ev_f["season"].unique(), reverse=True))
        races = (ev_f[ev_f["season"] == season].groupby(["round", "event_name"])
                 .agg(n_sc=("type", lambda t: (t == "SC").sum()), n_vsc=("type", lambda t: (t == "VSC").sum()))
                 .reset_index())
        labels = {r["round"]: f"R{r['round']} · {r['event_name']} ("
                  + ", ".join(f"{r['n_' + t.lower()]} {t}" for t in types_shown) + ")" for _, r in races.iterrows()}
        rnd = c2.selectbox("Race", list(labels), format_func=labels.get)

        laps = load("laps.parquet", ("season", "round", "event_name", "driver", "team", "lap_number",
                                     "position", "pit_in"))
        race = laps[(laps["season"] == season) & (laps["round"] == rnd)].dropna(subset=["position"])
        race_ev = events[(events["season"] == season) & (events["round"] == rnd)]

        fig = go.Figure()
        for _, e in race_ev.iterrows():
            colour = "rgba(255, 200, 0, 0.30)" if e["type"] == "SC" else "rgba(255, 120, 0, 0.18)"
            label = e["type"] + ("" if e["included"] else " (excluded)")
            fig.add_vrect(x0=e["start_lap"] - 0.5, x1=e["end_lap"] + 0.5, fillcolor=colour, line_width=0,
                          annotation_text=label, annotation_position="top left")
        seen = set()
        order = race.groupby("driver")["position"].last().sort_values().index
        for drv in order:
            d = race[race["driver"] == drv].sort_values("lap_number")
            team = d["team"].iloc[0]
            dash = "dash" if team in seen else "solid"
            seen.add(team)
            fig.add_scatter(x=d["lap_number"], y=d["position"], mode="lines", name=drv,
                            line=dict(color=team_colour(team), width=2.5, dash=dash),
                            hovertemplate=f"{drv} ({team})<br>Lap %{{x}}: P%{{y}}<extra></extra>")
        stops = race[race["pit_in"]]
        fig.add_scatter(x=stops["lap_number"], y=stops["position"], mode="markers", name="Pit stop",
                        marker=dict(symbol="triangle-down", size=11, color="black"),
                        text=stops["driver"], hovertemplate="%{text} pits on lap %{x}<extra></extra>")
        fig.update_layout(title=f"{season} {race['event_name'].iloc[0]}: position by lap",
                          xaxis_title="Lap", yaxis=dict(title="Position", dtick=1,
                                                          range=[race["position"].max() + 0.5, 0.5]))
        show(fig, "Each line is a driver (team colours; dashed = second driver); yellow bands are Safety Cars, "
                  "orange bands Virtual Safety Cars, and black triangles mark pit stops. The chart always shows the "
                  "whole race; the table below follows the Condition filter.", height=640)

        dec = audit_f[(audit_f["season"] == season) & (audit_f["round"] == rnd)].sort_values(["start_lap", "position"])
        if dec.empty:
            why = race_ev.loc[race_ev["type"].isin(types_shown), "excluded_reason"].dropna().unique()
            st.info(f"No {' or '.join(types_shown)} decisions to judge in this race"
                    + (f" (excluded: {', '.join(why)})." if len(why) else "."))
        else:
            agree_rate = dec["agree"].mean()
            st.markdown(f"**Every {" and ".join(types_shown)} decision in this race** · teams matched the model in **{agree_rate:.0%}** of calls")
            table = pd.DataFrame({
                "Lap": dec["start_lap"], "Type": dec["event_type"], "Driver": dec["driver"], "Team": dec["team"],
                "Pos": dec["position"], "Tyre": dec["compound"].str.title(), "Age": dec["tyre_age"],
                "Laps left": dec["laps_remaining"], "Decision": dec["decision"].map(CALL_LABEL),
                "Model call": dec["model_call"].map(CALL_LABEL),
                "Agree": np.where(dec["agree"], "✅", "❌"),
                "Positions lost": dec["positions_lost"].round(1), "Points lost": dec["points_lost"].round(1),
            })
            st.dataframe(table, hide_index=True, height=min(38 * (len(table) + 1), 600))
            st.caption("Positions and points lost are expected values from the simulation: what the team gave up "
                       "versus the model's Balanced call (zero when they agree). Drivers who had pitted just before the "
                       "caution, or whose tyre data is wrong, aren't listed.")

# ================================================================ 4. DECISION AUDIT
with tabs[3]:
    st.subheader("How often do teams get it right?")
    a = audit_f
    if a.empty:
        st.info(NO_DATA)
    else:
        st.markdown(SHOWING)
        copies = a[a["copied_car_ahead"] == True]  # noqa: E712
        k = st.columns(4)
        k[0].metric("Agreement with the model", pct(a["agree"].mean()), help="Share of calls matching the Balanced call")
        k[1].metric("Clear errors", pct(a["clear_error"].mean()), help="Calls costing at least 0.5 expected points")
        k[2].metric("Expected points lost", f"{a['points_lost'].sum():,.0f}",
                    f"{a['points_lost'].mean():.2f} per decision", delta_color="off", delta_arrow="off")
        k[3].metric("Herding error rate", pct((~copies["agree"]).mean() if len(copies) else np.nan),
                    help="Of drivers who copied the car ahead, the share the model disagrees with")
        st.caption("Disagreeing with the Balanced model isn't always a mistake: a team "
                   "protecting a result may rationally choose differently.")

    with st.expander(KEY_FINDINGS_TITLE, expanded=True):
        st.markdown(KEY_FINDINGS)

    if not a.empty:
        c1, c2 = st.columns(2)
        with c1:
            t = (a.groupby("team").agg(points_lost=("points_lost", "sum"), n=("points_lost", "size"),
                                       per=("points_lost", "mean")).sort_values("points_lost"))
            fig = go.Figure(go.Bar(x=t["points_lost"], y=t.index, orientation="h",
                                   marker_color=[team_colour(x) for x in t.index],
                                   customdata=np.c_[t["n"], t["per"]],
                                   hovertemplate="%{y}: %{x:.0f} pts lost<br>%{customdata[0]} decisions, "
                                                 "%{customdata[1]:.2f} per decision<extra></extra>"))
            fig.update_layout(title="Expected points lost by team", xaxis_title="Expected points lost")
            show(fig, "Total expected points each team gave up by not following the model; teams with more cars "
                      "running more seasons naturally have more decisions.", height=max(420, 26 * len(t)))
        with c2:
            x_min, x_max = ERA_SPAN[eras_shown[0]][0], ERA_SPAN[eras_shown[-1]][1]
            s = a.groupby("season")["agree"].agg(["mean", "size"]).reindex(range(int(x_min + 0.5), int(x_max + 0.5)))
            fig = go.Figure()
            for era in eras_shown:
                x0, x1 = ERA_SPAN[era]
                fig.add_vrect(x0=x0, x1=x1, fillcolor=ERA_SHADE[era], line_width=0,
                              annotation_text=era, annotation_position="top left")
            fig.add_scatter(x=s.index, y=s["mean"], mode="lines+markers", line=dict(color="#333", width=3),
                            marker=dict(size=10), customdata=s["size"],
                            hovertemplate="%{x}: %{y:.0%} of %{customdata} decisions<extra></extra>")
            fig.update_layout(title="Agreement with the model by season", xaxis=dict(title="Season", dtick=1, range=[x_min, x_max]),
                              yaxis=dict(title="Agreement", tickformat=".0%", range=[0.4, 1]))
            show(fig, "Share of pit calls each season that matched the model; shaded bands mark the "
                      "regulation eras.", height=420)

        c1, c2, c3 = st.columns(3)
        with c1:
            e = a.groupby("era_short")["agree"].mean().reindex(eras_shown)
            fig = go.Figure(go.Bar(x=e.index, y=e.values, marker_color=[ERA_COLOUR[x] for x in e.index],
                                   text=[pct(v) for v in e.values], textposition="outside"))
            fig.update_layout(title="Agreement by era", xaxis_type="category",
                              yaxis=dict(tickformat=".0%", range=[0, 1]))
            show(fig, "Share of calls matching the model in each era: did teams get better as the cars and tyres changed?", height=380)
        with c2:
            t = a.groupby("event_type")["agree"].mean().reindex(types_shown)
            fig = go.Figure(go.Bar(x=[COND_SHORT[x] for x in t.index], y=t.values,
                                   marker_color=[COND_COLOUR[x] for x in t.index],
                                   text=[pct(v) for v in t.values], textposition="outside"))
            fig.update_layout(title="Agreement: SC vs VSC", yaxis=dict(tickformat=".0%", range=[0, 1]))
            show(fig, "Full Safety Cars make pitting cheap and the call harder; Virtual SCs are usually a clearer "
                      "'stay out'.", height=380)
        with c3:
            has = a[a["copied_car_ahead"].notna()]
            h = has.groupby(has["copied_car_ahead"].astype(bool))["agree"].apply(lambda s: 1 - s.mean())
            fig = go.Figure(go.Bar(x=["Copied car ahead", "Did the opposite"],
                                   y=[h.get(True, np.nan), h.get(False, np.nan)],
                                   marker_color=["#555", "#AAA"],
                                   text=[pct(h.get(True, np.nan)), pct(h.get(False, np.nan))], textposition="outside"))
            fig.update_layout(title="Herding: error rate", yaxis=dict(title="Model disagrees", tickformat=".0%",
                                                                     range=[0, 0.6]))
            show(fig, f"{pct(has['copied_car_ahead'].astype(bool).mean())} of drivers copied the car directly ahead; "
                      "the bars show how often the model disagreed with each group.", height=380)

        st.markdown("**The 10 costliest calls**")
        w = a.nlargest(10, "points_lost")
        st.dataframe(pd.DataFrame({
            "Season": w["season"], "Race": w["event_name"], "Type": w["event_type"], "Lap": w["start_lap"],
            "Driver": w["driver"], "Team": w["team"], "Pos": w["position"],
            "Tyre": w["compound"].str.title() + " (" + w["tyre_age"].astype(str) + ")",
            "Laps left": w["laps_remaining"], "Decision": w["decision"].map(CALL_LABEL),
            "Model": w["model_call"].map(CALL_LABEL), "Points lost": w["points_lost"].round(1),
            "Positions lost": w["positions_lost"].round(1)}), hide_index=True)
        st.caption("The calls where the model thinks the team gave up the most expected points; some are debatable, "
                   "e.g. the model is sceptical of early stops from the front.")

# ================================================================ 5. TYRES, TRACKS & ERAS
with tabs[4]:
    st.subheader("What drives the decision")
    deg = P["degradation"]
    conds_shown = ["GREEN"] + types_shown
    era_tracks_shown = [v for e in eras_shown for v in P["tracks"][e].values()]
    n_stops = sum(v[c]["n"] for v in era_tracks_shown for c in conds_shown)
    n_dry = sum(v["PASS"]["n"] for v in era_tracks_shown)
    if n_stops == 0:
        st.info(NO_DATA)
    else:
        st.markdown(f"**Showing {count(n_stops, 'measured pit stop')} from {count(n_dry, 'dry race')}** "
                    f"({'all eras' if f_era == 'All' else f_era}, green flag + {COND_FILTER[f_type]})"
                    + (". The two track charts need a single era, so they show 2022-25 until you pick one."
                       if f_era == "All" else ""))
    fig = make_subplots(rows=1, cols=len(eras_shown), shared_yaxes=True,
                        subplot_titles=[{"2018-21": "2018-21 · 13-inch tyres", "2022-25": "2022-25 · ground effect",
                                         "2026": "2026 · new rules"}[e] for e in eras_shown])
    ages = np.arange(0, 41)
    for i, era in enumerate(eras_shown, start=1):
        for c in models.DEG_COMPOUNDS:
            off, slope, quad = models._deg_coefs(P, era, c)
            fig.add_scatter(x=ages, y=off + slope * ages + quad * ages ** 2, mode="lines", name=c.title(),
                            line=dict(color=COMPOUND_COLOUR[c], width=4), showlegend=i == 1,
                            row=1, col=i, hovertemplate=f"{c.title()}: %{{y:.2f}} s at %{{x}} laps<extra></extra>")
        fig.update_xaxes(title_text="Tyre age (laps)", row=1, col=i)
    fig.update_yaxes(title_text="Seconds slower than a fresh soft", row=1, col=1)
    fig.update_layout(title="Tyre degradation by compound and era")
    show(fig, "How much slower a car gets per lap as its tyres age (fuel effect removed); steeper lines mean tyres "
              "wear out faster.", height=440)

    c1, c2 = st.columns([1.3, 1])
    era_pl = f_era if f_era != "All" else "2022-25"
    with c1:
        pl = pd.DataFrame([
            {"track": track_label(t), **{c: models.track_info(P, t, era_pl)[c]["value"] for c in CONDITIONS},
             **{f"{c}_src": "{n} stops, {w_own:.0%} weight on own data".format(**models.track_info(P, t, era_pl)[c]) for c in CONDITIONS}}
            for t in models.tracks_in_era(P, era_pl)]).sort_values("GREEN")
        fig = go.Figure()
        for c, col, name in [("GREEN", "#2E7D32", "Green flag"), ("VSC", "#FF8C00", "Virtual SC"),
                             ("SC", "#E6B800", "Safety Car")]:
            if c not in conds_shown:
                continue
            fig.add_bar(y=pl["track"], x=pl[c], name=name, orientation="h", marker_color=col,
                        customdata=pl[f"{c}_src"],
                        hovertemplate="%{y}: %{x:.1f} s<br>%{customdata}<extra>" + name + "</extra>")
        fig.update_layout(barmode="group", title=f"Pit stop time loss by track ({era_pl})",
                          xaxis_title="Seconds lost by pitting",
                          legend=dict(orientation="h", y=-0.06, x=0.5, xanchor="center", yanchor="top"))
        show(fig, "How many seconds a pit stop costs versus staying out; under an SC or VSC the rest of the field "
                  "is slow, so stopping is cheaper than under green.", height=1000)
    with c2:
        th = groups[groups["era"] == era_pl].sort_values("pass_threshold_s")
        gcol = {"easy": "#2E7D32", "medium": "#E6B800", "hard": "#D7263D"}
        fig = go.Figure(go.Bar(y=th["circuit"].map(track_label), x=th["pass_threshold_s"], orientation="h",
                               marker_color=th["track_group"].map(gcol),
                               customdata=np.stack([th["track_group"], th["races"], th["w_own"].map("{:.0%}".format)], axis=1),
                               hovertemplate="%{y}: %{x:.2f} s/lap (%{customdata[0]})<br>%{customdata[1]} dry races, %{customdata[2]} weight on own data<extra></extra>"))
        fig.update_layout(title=f"Overtaking difficulty ({era_pl})", xaxis_title="Extra pace needed to pass (s/lap)")
        show(fig, "How much faster you must be to get past a car on track, from on-track passes per lap; "
                  "green = easy, yellow = medium, red = hard.", height=1000)

    # Era comparison
    races_per_era = load("laps.parquet", ("season", "round", "era")).drop_duplicates(["season", "round"])
    races_per_era = races_per_era.assign(era_short=races_per_era["era"].map(models.era_key)).groupby("era_short").size()
    comp = pd.DataFrame(index=ERAS)
    comp["deg"] = [np.mean([deg["slope"].get(f"{e}|{c}", np.nan) for c in models.DEG_COMPOUNDS]) for e in ERAS]
    comp["sc_saving"] = [P["pit_loss"]["era"][f"{e}|GREEN"]["value"] - P["pit_loss"]["era"][f"{e}|SC"]["value"] for e in ERAS]
    sc_dec = decisions[decisions["event_type"] == "SC"]
    comp["pit_sc"] = sc_dec.groupby("era_short")["decision"].apply(lambda s: (s == "PIT").mean())
    comp["agree"] = audit.groupby("era_short")["agree"].mean()
    cnt = events.groupby(["era_short", "type"]).size().unstack(fill_value=0)
    comp["sc_per_race"] = cnt["SC"] / races_per_era
    comp["vsc_per_race"] = cnt["VSC"] / races_per_era
    fig = make_subplots(rows=1, cols=5, subplot_titles=[
        "Tyre wear (s per lap of age)", "SC pit saving (s)", "Share pitting under SC", "Agreement with model",
        "Cautions per race"])
    specs = [("deg", ".3f"), ("sc_saving", ".1f"), ("pit_sc", ".0%"), ("agree", ".0%")]
    for i, (col, fmt) in enumerate(specs, start=1):
        fig.add_bar(x=comp.index, y=comp[col], marker_color=list(ERA_COLOUR.values()), showlegend=False, row=1, col=i,
                    text=[format(v, fmt) for v in comp[col]], textposition="outside",
                    hovertemplate="%{x}: %{y:" + fmt + "}<extra></extra>")
        fig.update_yaxes(tickformat=fmt if "%" in fmt else None, row=1, col=i, rangemode="tozero")
    fig.add_bar(x=comp.index, y=comp["sc_per_race"], name="SC", marker_color="#E6B800", row=1, col=5)
    fig.add_bar(x=comp.index, y=comp["vsc_per_race"], name="VSC", marker_color="#FF8C00", row=1, col=5)
    fig.update_layout(barmode="stack", title="The three eras compared (always all eras, SC + VSC)",
                      legend=dict(orientation="h", y=-0.15))
    fig.update_yaxes(range=[0, 1.05], row=1, col=3)
    fig.update_yaxes(range=[0, 1.05], row=1, col=4)
    show(fig, "Side by side: how fast tyres wear, how much time a Safety Car saves on a stop, how often teams pit "
              "under it, how often they match the model, and how many cautions each race has.", height=460)

# ================================================================ 6. ABOUT
with tabs[5]:
    st.subheader("How the model works, in plain English")
    st.markdown(f"""
**The question.** When a Safety Car (SC) or Virtual Safety Car (VSC) comes out, a pit stop costs less time than
usual, because everyone else is driving slowly. Should a team take that cheap stop, or keep track position?

**The four building blocks**
1. **Tyre wear.** Every lap of tyre age costs a little time, more for softer tyres and in newer eras. We measured this
   on {P['degradation']['n_laps']:,} clean green-flag laps, comparing each driver against their own laps in the same race,
   after removing the effect of fuel burning off (about 0.05 s per lap).
2. **Pit stop cost.** The extra time a pitting car needs for the stretch around the pit lane, compared with cars that
   passed the same spot within 20 seconds and stayed out: typically 22-23 s under green, 16-19 s under a Safety Car and
   15-18 s under a VSC. Under a Safety Car the bigger gain comes from the field bunching up afterwards.
3. **Overtaking difficulty.** How often cars pass each other on track at each circuit, turned into how much faster you
   must be on a lap to get past: from about 0.4 s per lap at the easiest tracks to 1.3 s per lap at Monaco.
4. **Simulation.** We play out the rest of the race 2,000 times, lap by lap, for you and the five cars ahead and
   behind, once if you pit and once if you stay out, under green, SC or VSC, with a random Safety Car length, rivals pitting at the historical rate and random car
   pace. **Balanced** picks the option with the most expected points, **Protect** the one most likely to keep you at
   or above a finishing floor, **Attack** the one most likely to reach a stretch target.

**Track numbers are blended.** A track with many stops in this era relies on its own data. With few, the model leans on
the same track in other eras, then on the era's typical value: weight on own data = n / (n + 10) for n stops, or
n / (n + 3) for n dry races (passing). A blend must also be plausible: 15-35 s under green, and 30-90% (SC) or 50-95%
(VSC) of that track's green stop. Open **"What data is this based on?"** on the Pit Wall to see the weights.

**Green flag as a comparison.** The simulator also runs under green-flag conditions (full pit loss, no bunching,
rivals pitting at the historical per-lap rate). This is a single "pit this lap or not?" comparison, **not a full
pit-timing optimiser**: if you stay out, the model lets you make one later stop at your best lap if you need it.

**How a past decision is judged.** We rerun each driver's real situation and compare their call with the Balanced
call. A "clear error" costs at least 0.5 expected points. Disagreeing isn't always a mistake: a team protecting a
championship result may rationally choose differently.

**Limitations to keep in mind**
- **Good for comparing PIT vs STAY, not for predicting an exact finish.** For drivers who stayed out, predicted position
  changes match reality on average; for drivers who pitted, the model is somewhat optimistic (about 0.3 places).
  For a single driver it typically misses by about 1.6 places.
- **Safety Car and VSC stops are rare.** Only about 280 SC and 80 VSC stops could be measured cleanly, so most tracks
  lean on typical values for those.
- **Tyre-set availability is unknown.** The model assumes the tyre you choose is available.
- **Simplified passing.** Lap by lap, a car gets past only once it has caught the car ahead *and* is faster than it
  by the track's threshold on that lap; otherwise it's stuck behind. There's no defending, DRS trains or mistakes.
- **Only one season of 2026 data** (23 races), so 2026 estimates are less certain.
- **2020 was a shortened COVID calendar** (17 races, several unusual venues).
- **2018 tyre names were relabelled.** Hypersoft/Ultrasoft/Supersoft etc. were mapped to Soft/Medium/Hard within each race.
- **Excluded events:** wet races, red flags, cautions starting on lap 1, and Safety Cars that led the field through the
  pit lane (e.g. 2025 Canada), where pit entries are not team decisions. Drivers who had pitted just before the caution, or whose
  tyre changes the feed missed, are left out too.
- **The audit covers Safety Car and VSC decisions only.** Auditing green-flag pit timing (undercuts and overcuts)
  is a possible extension.
- **Every car has the same average pace** (plus random noise), so the model doesn't know the leader usually has the
  fastest car. That's one reason it is sceptical of stops from the front, e.g. Verstappen, Canada 2022.
- Only the five cars ahead and behind are modelled; retirements and penalties are not simulated; rivals who pit fit the
  same tyre as you.

**Credits.** Lap and race-control data from **[TracingInsights](https://github.com/TracingInsights)**, produced with
**[FastF1](https://github.com/theOehrly/Fast-F1)**, the open-source Python library for Formula 1 timing data.
This is an unofficial student project, not associated with Formula 1.
""")
