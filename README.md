# F1 pit strategy under Safety Cars

A small Streamlit dashboard for an MBA sports-analytics class. The question it asks:
**when a Safety Car (SC) or Virtual Safety Car (VSC) comes out, should a team pit or stay out,
and how often do real teams get it wrong?**

Seasons covered: every season from 2018 to 2026, grouped into three eras: 2018–21 (high downforce, 13-inch tyres),
2022–25 (ground effect, 18-inch tyres) and 2026 (new regulations).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python pipeline/run_all.py --download
```

`--download` fetches only the race-level files we need (about 180 MB). Leave it off to rebuild
from data you've already downloaded.

## Start the dashboard

```bash
cd ~/Documents/f1-sc-dashboard
.venv/bin/streamlit run app.py
```

Then open http://localhost:8501 in your browser. Stop it with Ctrl+C in the terminal.
The app only reads `data/processed/`; rebuild that with `pipeline/run_all.py` then `pipeline/audit.py`.

## Project layout

| Path | What it is |
|---|---|
| `pipeline/config.py` | Seasons, eras and repo links |
| `pipeline/download.py` | Shallow, sparse git clone of the race files |
| `pipeline/build_laps.py` | Raw JSON → `data/processed/laps.parquet` |
| `pipeline/build_events.py` | SC/VSC events and pit/stay decisions |
| `pipeline/models.py` | Degradation, pit loss, overtaking, SC length, `simulate()`, risk profiles |
| `pipeline/evaluate.py` | Sanity checks and predicted-vs-actual backtest |
| `pipeline/audit.py` | Precomputes the audit of every historical call + decision maps for the app |
| `pipeline/run_all.py` | Runs everything (incl. model fit) and prints a summary |
| `app.py` | Streamlit dashboard (6 tabs) |
| `notebooks/f1_sc_analysis.ipynb` | Step-by-step analysis and check of the deck's numbers (also needs `matplotlib` and `notebook`) |

## How events and decisions are defined

- **Caution lap:** a lap whose track status contains `4` (Safety Car) or `6`/`7` (VSC). We use
  the **race leader's** laps, so "lap 30" means the leader's lap 30.
- **Event:** a run of consecutive caution laps. If any lap had a full Safety Car it counts as SC,
  otherwise VSC.
- **Left out:** events with a red flag, events starting on lap 1, wet races (intermediate or
  wet tyres used, or rain recorded), and events where a quarter of the field logs 2+ pit entries
  (the Safety Car led the field through the pit lane, e.g. 2025 Canada, or the pit data is broken).
- **Decision:** every driver still running when the caution came out. **PIT** means they entered
  the pit lane between the moment race control deployed the SC/VSC and the end of the event.
  Otherwise **STAY**.
- **Drivers left out:** those who pitted just before the caution (the snapshot still shows their old tyres), and those
  whose earlier tyre change the feed missed (mostly 2018 China and 2020 Austria).
- **Tyre names:** 2018 used Pirelli's old names (Hypersoft, Ultrasoft…). Each 2018 race used three
  dry compounds; we relabel them Soft / Medium / Hard within the race, as Pirelli has done since 2019.
  The original name is kept in `compound_name`.
- **Flags (not exclusions):** 2020 is marked as the shortened COVID calendar, and races where fewer than
  half the scheduled laps were run under green are marked `race_low_green`.
- **Snapshot:** position, tyres and gaps come from the end of the lap *before* the caution.

## The models (each fits on a slide)

All assumptions are named constants at the top of `pipeline/models.py`.

1. **Tyre degradation.** Each lap of tyre age costs a fixed amount of time (by era and compound),
   plus a fixed offset per compound (forced into the order Soft ≤ Medium ≤ Hard). Measured on clean green-flag laps in dry races, comparing each
   driver against their own laps in the same race, after removing fuel burn-off (0.05 s per lap).
2. **Pit loss.** The extra time a pitting car needs for the stretch around the pit lane (end of sector 2 to the end of the
   next sector 1), compared with cars that passed the same spot within 20 s and stayed out. SC/VSC stops in the first
   10 s (field not slowed yet) and SC stops after 2 minutes (queue already formed) are left out.
3. **Overtaking difficulty.** On-track passes per green lap at each circuit, scaled to the pace advantage
   you need on a lap to pass: 0.3 to 1.5 s/lap (about 0.4 to 1.3 after blending, Monaco hardest).
   **Blending (pit loss and overtaking):** estimate = (n × own value + k × fallback) / (n + k), with k = 10 stops or 3 dry
   races. "Own" is this track in this era; the fallback is the same track in other eras, itself blended with the
   era's typical value (for SC/VSC: the typical share of that track's green stop). Pit-loss blends outside 15–35 s
   (green), 30–90% (SC) or 50–95% (VSC) of the green stop drop to the next level; currently none do. The weights
   are in `model_params.json` (`tracks`) and on the Pit Wall under "What data is this based on?".
4. **Simulation.** Plays out the rest of the race 2,000 times for you and 5 cars either side, once if
   you pit and once if you stay, under green, SC or VSC, with a random SC length, rivals pitting at the
   historical rate and random car pace. Passing is simulated lap by lap: a car gets past once it has
   caught the car ahead *and* is faster than it by the track's threshold on that lap.
   Green flag is a comparison case: full pit loss, no bunching, rivals pit at the historical per-lap
   green rate. It answers "pit this lap or not?", not full pit-timing optimisation.
   Two-compound rule: if you haven't run two dry compounds yet, staying out means a mandatory
   green-flag stop later, and pitting must fit a different compound.
5. **Risk profiles.** Balanced maximises expected points; Protect maximises the chance of finishing no
   worse than a floor (default: current position + 3); Attack maximises the chance of a stretch target
   (default: current position − 2). The risk premium is the expected points Protect gives up.

Run `python pipeline/evaluate.py` for the sanity checks and the backtest, and
`python pipeline/audit.py` (~6 min) to precompute the app's data: `audit_decisions`, `audit_aggregates`,
`decision_map` and `track_groups` parquet files. A call is judged against the Balanced call, with
rivals pitting at the historical rate for similar situations (what the team could expect).

**Known simplifications:** tyres don't age during SC/VSC, only the 5 cars ahead and behind are
modelled, retirements and penalties aren't simulated, rivals who pit fit the same compound as you and
are in the same position on the two-compound rule, every car has the same average pace (so the model
doesn't know the leader is usually fastest and is sceptical of stops from the front), and the audit
covers SC/VSC decisions only (a green-flag pit-timing audit is a possible extension).

## Key findings

From the audit of 2,480 SC/VSC calls, 2018–2026. ⚠️ = small sample. Also shown in the Decision Audit tab.

1. **Teams make the model's call 71% of the time, and no era clearly stands out:** 73% (2018–21), 70% (2022–25),
   70% (2026); by season from 83% (2019) to 66% (2022). Ferrari lose the most, 1.14 expected points per call, but are
   statistically level with McLaren (0.94) and Mercedes (0.87). Williams lose 0.18, but cars at the back have few points
   to lose. ⚠️ A third of Ferrari's total comes from the single 2026 season.
2. **The mandatory stop is where points are lost:** 68% of all points lost come from cars that hadn't yet used two tyre
   types. Under SC the model pits such a car 87% of the time; teams do it 60% of the time.
3. **VSC stops are the weak spot:** only 49% match the model, against 80% of VSC stay-outs (⚠️ 235 stops). Agreement is 67%
   under SC and 74% under VSC. 76% of drivers follow the car ahead; they match the model more often (75% vs 58%), but the
   difference in points lost (0.55 vs 0.65 per call) is within noise.
4. **A Safety Car can flip the call, mostly because the field bunches up.** Barcelona 2022–25, P6, 15 laps left,
   25-lap-old mediums: STAY under green (stop costs 23 s), PIT under SC (17 s), STAY under VSC (18 s, but no bunching).
   One scenario: with 20-lap-old tyres, SC is a narrow STAY.
5. **Playing safe has a price.** Protect and Balanced disagree in 9% of real decisions, at an average cost of 1.3
   expected points. Example: Silverstone 2022–25, SC, P5, 28 laps left, 18-lap-old mediums: Balanced says STAY, Protect
   says PIT (99% vs 94% chance of P8 or better). Risk premium: about 1.6 expected points.

Fixes have moved some headlines. Simulating passing lap by lap took the model from pitting *less* often than teams
to *more* often (now 36% vs 31%), so "teams are too cautious" depends on how passing is modelled. Removing 78 wrongly
recorded decisions cut points lost by 11%, and "under SC, staying out is the riskier call" no longer holds.

## Data sources and credits

- Lap and race-control data: **[TracingInsights](https://github.com/TracingInsights)**, which
  publishes pre-extracted data in one repo per season (`https://github.com/TracingInsights/<year>`,
  e.g. [2018](https://github.com/TracingInsights/2018) … [2026](https://github.com/TracingInsights/2026)).
- That data is produced with **[FastF1](https://github.com/theOehrly/Fast-F1)**, the open-source
  Python library for F1 timing data.

### Licences and what this repo redistributes

- **TracingInsights data** is published under permissive open-source licences:
  - 2018–2024: the **MIT License**, © 2023–2024 TracingInsights-Archive. The 2018 repo is dual MIT / Apache 2.0.
  - 2025–2026: the **Apache License 2.0**.

  Both allow copying, modifying and redistributing, provided the copyright and licence notices are kept.
  Their licence texts are in [`LICENSES/`](LICENSES/).
- **What's in this repo:** only *processed* files derived from that data (`data/processed/`). We parsed, filtered,
  relabelled and aggregated it; nothing in the repo is a raw TracingInsights file. Download the raw data
  yourself with `pipeline/run_all.py --download`.
- **Formula 1 timing data** comes originally from Formula 1's live timing feeds. F1, FORMULA 1 and related marks
  belong to Formula One Licensing B.V. This is an unofficial, non-commercial teaching project, not associated
  with or endorsed by Formula 1, the FIA, any team, TracingInsights or FastF1. No official F1 images are used.
