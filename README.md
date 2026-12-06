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
2. **Pit loss.** The extra time a pitting car spends on its in-lap and out-lap, compared with cars that
   stayed out on the same two laps under the same conditions (green, SC or VSC). Circuit median, or
   the era median if a circuit has fewer than 3 stops; a caution stop costs 40–100% of a green stop.
3. **Overtaking difficulty.** On-track passes per green lap at each circuit, scaled to the pace advantage
   you need on a lap to pass: 0.3 s/lap at the easiest track up to 1.5 s/lap at Monaco.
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
`python pipeline/audit.py` (~2 min) to precompute the app's data: `audit_decisions`, `audit_aggregates`,
`decision_map` and `track_groups` parquet files. A call is judged against the Balanced call, with
rivals pitting at the historical rate for similar situations (what the team could expect).

**Known simplifications:** tyres don't age during SC/VSC, only the 5 cars ahead and behind are
modelled, retirements and penalties aren't simulated, rivals who pit fit the same compound as you and
are in the same position on the two-compound rule, every car has the same average pace (so the model
doesn't know the leader is usually fastest and is sceptical of stops from the front), and the audit
covers SC/VSC decisions only (a green-flag pit-timing audit is a possible extension).

## Key findings

From the audit of 2,519 SC/VSC calls, 2018–2026. ⚠️ = small sample. Also shown at the top of the Decision Audit tab.

1. **Teams make the model's call 70% of the time, and agreement is slipping:** 72% (2018–21), 69% (2022–25),
   68% (2026); by season from 85% (2019) to 63% (2022). Ferrari lose the most, 1.36 expected points per call,
   mostly by staying out when the model says pit; Williams lose 0.19. Front-runners have more at stake and the model
   gives every car the same pace; ⚠️ about a third of Ferrari's total comes from the single 2026 season.
2. **Copying the car ahead isn't costly; breaking from the pack is.** 75% copy. Copiers lose 0.57 points per call,
   against 0.80 for those who don't (an association, not proof: copying is common when the call is obvious).
3. **Under SC, the costly mistake is staying out; under VSC, it's pitting.** Under SC, 23% of stay-outs are clear
   errors against 16% of stops. Under VSC, only 48% of stops match the model, at 0.88 points each (⚠️ 230 stops).
4. **A Safety Car is worth ~14 s, enough to flip the call.** Catalunya, P6, 15 laps left, 20-lap-old mediums: STAY
   under green (stop costs 22.9 s), PIT under SC (9.2 s; a close call), still STAY under VSC (~4 s saved).
5. **Playing safe has a price.** 2026 Yas Marina finale scenario (P4, 8 laps left, SC): Balanced says PIT, Protect
   says STAY (68% vs 54% chance of holding P4). Risk premium: 0.2 expected points. One illustrative scenario.

After the early-stop fix (passing simulated lap by lap), the headline direction reversed. The model went from pitting
*less* often than teams (75% agreement, 14% clear errors, 2026 the best era at 78%) to pitting *more* often
(~39% vs 28–34%; 70% agreement, 18% clear errors). So "teams are too cautious" depends on how passing is modelled.
The herding pattern and "SC calls are harder than VSC calls" held in both versions.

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
