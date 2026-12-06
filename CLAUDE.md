# F1 pit strategy under Safety Cars — project brief

Small Streamlit dashboard for an MBA sports-analytics class:
**"F1 pit strategy under Safety Cars (SC) and Virtual Safety Cars (VSC)"**.

- **Core question:** when an SC/VSC comes out, should a team pit or stay out, and how often do real teams get it wrong?
- The user can pick a **risk profile**: protect a result / maximise points / attack.
- **Audience:** MBA students, not engineers. Every model must be simple, transparent and explainable in a sentence or two. Clarity beats sophistication.
- **Build budget:** under an hour in total. Don't over-engineer.

## Stack
Python 3.11+ (machine has 3.14), pandas, numpy, plotly, streamlit, pyarrow. Virtual env in `.venv/`, deps in `requirements.txt`.

## Layout
- `pipeline/` — data download, parsing and models
- `app.py` — Streamlit app
- `data/raw/` — sparse git clones of TracingInsights repos (gitignored)
- `data/processed/` — parquet outputs
- `README.md` — must credit TracingInsights and FastF1

## Data
Pre-extracted FastF1 data from TracingInsights on GitHub (no F1 account needed), **all seasons 2018–2026**,
repo `https://github.com/TracingInsights/<year>` for each year:
- 2018–2021 — era "2018-21: high downforce, 13-inch tyres"
- 2022–2025 — era "2022-25: ground effect, 18-inch tyres"
- 2026 — era "2026 regulations"

Flag (don't drop) 2020, the shortened COVID calendar, and races with almost no green-flag laps.

The repos are huge. Never clone them fully: use `git clone --depth 1 --filter=blob:none --sparse`, then no-cone sparse-checkout of only
`*/Race/session_laptimes.json`, `*/Race/rcm.json`, `*/Race/session_info.json`. Skip Sprint races.

`session_laptimes.json` is a dict of parallel lists with abbreviated FastF1 names:
time=lap time (s), lap, compound, stint, life=tyre life, fresh=fresh tyre, pos=position, status=track status, sesT=session time at lap end (s),
pin/pout=pit in/out time ('None' string when absent), drv, team, iacc=is_accurate, wR=rainfall, ff1G=FastF1-generated lap.
`rcm.json` = race-control messages (time, cat, msg, status, flag, lap).

## Definitions
- **SC/VSC event:** consecutive laps whose track status contains '4' (SC) or '6'/'7' (VSC). Exclude red-flag ('5') events and wet races (any INTERMEDIATE/WET tyre or rainfall). Decided: keep this strict rule, so races with recorded rain but only dry tyres (2019 Monaco, 2023 Belgium) stay excluded.
- **Decision:** one row per driver running when the event started. PIT if they pitted during the event's laps, else STAY. Gaps come from session time at the end of the lap before deployment.

## Models (pipeline/models.py)
All assumptions are named constants at the top of the file; params cached in `data/processed/model_params.json`.
`pipeline/evaluate.py` runs the 3 sanity checks + predicted-vs-actual backtest.
Deliberate deviations from the original brief (agreed reasons, keep unless the user changes them):
- FUEL_S_PER_LAP 0.05 (brief 0.03): the data implies 0.05; with 0.03 tyre wear looked ~zero.
- Degradation fitted within each driver-race (removes car-pace bias). Linear; quadratic only improved error 0.6%.
  Compound offsets constrained SOFT <= MEDIUM <= HARD (pool-adjacent-violators: MEDIUM and HARD share one offset).
- Pit loss vs non-pitting cars on the same two laps under the same conditions (driver's own median SC lap was too noisy). Caution stops clipped to 40-100% of green (21 of 77 SC track/era values hit a limit, e.g. Barcelona measures -15 s; the app flags these).
- Track parameters (pit loss, passing threshold) resolve track+era -> track (all eras) -> era median, with minimums of 3 stops / 2 dry races at both track levels. `params["tracks"][era][circuit]` stores value, level, n, races for every circuit raced in that era (wet races count as raced); it is also the app's track list. Passing uses one common scale across eras. Track groups are terciles within each era.
- 2026 Bahrain GP was held at Sepang (feed label "Kuala Lumpur"); never alias it to Sakhir.
- Passing simulated lap by lap: a car passes once it has closed the gap AND is faster by the track threshold on that lap (else stuck STUCK_GAP_S behind). Thresholds back to the brief's 0.3-1.5 s. CAR_PACE_SD_S 0.30 (first guess 0.15).
- simulate() supports event_type GREEN (comparison case): full green pit loss, no bunching, no caution, rival share = historical per-lap green pit rate by laps remaining x tyre age. Audit stays SC/VSC only; decision map includes GREEN.
- Known bias: model is ~0.4 places too optimistic for SC/VSC pitters (stayers match well); every car has equal mean pace.

- Two-compound rule enforced in simulate() via `two_compounds_used` (decisions table has it from stint history).
- Events where >= 25% of the field logs 2+ pit entries are excluded (pit-lane drive-throughs, e.g. 2025 Canada).
- Audit (pipeline/audit.py) judges calls vs the Balanced call with rivals at the historical pit rate; stayers' PIT option uses the best allowed compound, pitters keep their actual compound. 'Clear error' = >= 0.5 expected points lost.

## App
`app.py` (Streamlit, 6 tabs) reads only data/processed/; run `.venv/bin/streamlit run app.py` (port 8501, config in .streamlit/config.toml). Data caches are keyed on file timestamps so the live app picks up pushed data. KEY_FINDINGS in app.py and the README list are typed by hand: refresh both after re-running the audit. Every chart needs a one-line plain-English caption for MBA students.

## Outputs
- `data/processed/laps.parquet` — all race laps
- `data/processed/events.parquet` — SC/VSC events
- `data/processed/decisions.parquet` — pit/stay decisions
- `data/processed/model_params.json` — fitted model parameters
- `data/processed/backtest.parquet` — predicted vs actual per decision
- `data/processed/audit_decisions.parquet`, `audit_aggregates.parquet`, `decision_map.parquet`, `track_groups.parquet` — precomputed for the app
