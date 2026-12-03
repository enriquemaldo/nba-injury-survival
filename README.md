# NBA Non-Contact Injury Survival Analysis

ECE 5904 · Enrique Maldonado · Virginia Tech

Pipeline for estimating NBA non-contact soft-tissue injury hazard from public
game, schedule and injury data (Transformer + DeepSurv, SHAP explanations).

**Status.** All five phases are complete: Phase 1 (injury labels, feasibility,
travel features), Phase 2 (landmark survival dataset, workload features,
baseline models), Phase 3 (within-player timing analysis, ablations, DeepSurv,
Transformer + DeepSurv), Phase 4 (one-time test-season evaluation, SHAP
explanations, Streamlit dashboard) and Phase 5 (temporal attribution,
event-prediction metrics, sensitivity analyses). The final report and
presentation are in progress.

**Main result.** On the sealed 2023-24 test season, the pre-specified
Transformer + DeepSurv (5 games) matched the Cox baseline (C-index 0.753 vs.
0.752; paired 95% CI for the difference -0.008 to +0.012). Injury history
drives most of the predictable risk; recent minutes add a smaller timing
signal, and travel and schedule contribute little.

```
src/
  config.py                  seasons, date windows, chronological split
  ingest/gamelogs.py         nba_api player-game logs, 2016-17 to 2025-26
  ingest/kaggle_injuries.py  load the injury-label dataset
  ingest/pst_scrape.py       Pro Sports Transactions scraper (site blocks scripts; not used)
  labels/taxonomy.py         injury tiers - every rule in one file
  labels/player_match.py     transaction names -> nba_api PLAYER_ID
  labels/episodes.py         transactions -> injury episodes
  labels/build.py            runs taxonomy + matching + episodes
  ingest/bio.py              player age, height, weight, draft year by season
  features/travel.py         venue per game + travel/schedule features
  features/workload.py       pre-game workload, scheduling and injury-history features
  survival/dataset.py        landmark survival dataset (time-to-event, censoring) + report
  models/coxph.py            Cox proportional-hazards model (strata, robust SEs)
  models/metrics.py          C-index, AUC/Brier at 14 days, calibration, Kaplan-Meier
  models/baselines.py        logistic regression, XGBoost, Cox + sensitivity runs
  analysis/within_player.py  does recent workload predict WHEN a player is injured?
  analysis/ablations.py      Cox feature-family ablations (paired CIs)
  analysis/transformer_ablations.py  feature-family ablations of the final 5-game Transformer
  sequence/build.py          previous-20-game sequences for the Transformer
  models/neural.py           DeepSurv and Transformer + DeepSurv (PyTorch)
  models/compare.py          all models compared + Update 3 evidence pack
  final/evaluate.py          ONE-TIME test-season evaluation (models refit on train + val)
  final/event_metrics.py     PR-AUC, precision, recall, F2 from the locked predictions
  final/sensitivity.py       sensitivity analyses of the final pipeline
  explain/shap_values.py     SHAP: exact for Cox, expected gradients for the Transformer
  explain/temporal.py        temporal attribution: previous games x per-game inputs
  explain/labels.py          readable names for every model input
  dashboard/prepare.py       data for the dashboard
app.py                       Streamlit dashboard (streamlit run app.py)
  feasibility.py             per-season event counts and summary report
  evidence.py                figures, PDF summary, label-audit sheet
tests/                       offline tests (labels, travel, Cox model, metrics, leakage)
reports/update1/             Update 1 reports, figures and label-audit results
reports/update2/             Update 2: survival dataset report and baseline results
reports/update3/             Update 3: neural models, timing analysis, ablations
reports/update4/             Update 4: final test evaluation and SHAP explanations
reference/arenas.csv         season-specific home arenas (hand-verified)
reference/neutral_sites.csv  bubble, international and NBA Cup Las Vegas games
```

## Data sources

| Source | Provides | Coverage |
|---|---|---|
| [nba_api](https://github.com/swar/nba_api) | player-game logs, schedules, player IDs | 2016-17 to 2025-26 |
| `reference/` tables (this repo) | arena coordinates and time zones by team-season; neutral-site games | 2016-17 to 2025-26 |
| [2016-2025 NBA Injury Data (Kaggle)](https://www.kaggle.com/datasets/jacquesoberweis/2016-2025-nba-injury-data) | Pro Sports Transactions injured-list transactions (date, team, player, note) | 2016-10-25 to 2025-01-12 |

The injury dataset contains injured-list transactions only (no day-to-day
"missed game" notes), so the event of interest is an injury that led to an
injured-list placement. A Pro Sports Transactions scraper is included, but the
site blocks automated requests, so the published dataset is used instead.

## Chronological split

| Split | Seasons |
|---|---|
| Train | 2016-17 to 2021-22 |
| Validation | 2022-23 |
| Test | 2023-24 |
| Supplementary | 2024-25, 2025-26 (labels incomplete; to be labeled from official injury reports) |

The split was moved back one season from the proposal because the injury
labels end in January 2025; this keeps train, validation and test on one
consistent label source.

---

## Running the pipeline

### Setup (once)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/test_pipeline.py          # every line should say "ok"
```

Always run scripts from the project root as modules (`python -m src....`).

### 1. Game logs (~10 min)

```bash
python -m src.ingest.gamelogs
```

Downloads regular-season, play-in (2020 onward) and playoff games. Writes `data/raw/gamelogs_all.csv` and `data/raw/nba_players.csv`.
Re-running skips seasons already downloaded; if stats.nba.com times out, run
it again.

### 2. Injury dataset

Download the CSV from the Kaggle page above, save it as
`data/raw/kaggle_injuries_2016_2025.csv`, then:

```bash
python -m src.ingest.kaggle_injuries
```

### 3. Labels, player IDs, episodes

```bash
python -m src.labels.build
```

Outputs in `data/interim/`:

| File | What it is |
|---|---|
| `injury_episodes.csv` | **one row per injury episode — the main label table** |
| `injury_rows_labeled.csv` | every "player out" transaction with tier, site, PLAYER_ID |
| `unmatched_names.csv` | names the matcher couldn't resolve |
| `fuzzy_matches.csv`, `uncertain_notes.csv`, `proxy_notes_by_site.csv` | audit files |

Unresolved names can be fixed by hand in `data/interim/manual_name_map.csv`
(`raw_name,season,PLAYER_ID`; blank season = all seasons).

### 4. Feasibility report

```bash
python -m src.feasibility
```

Writes `data/processed/feasibility_report.md`: events per season by tier,
split totals, events by body site, name-match rate and the split totals.

### 5. Travel and schedule features

```bash
python -m src.features.travel
```

Gives every team-game a venue: the home team's arena **for that season**
(Pistons 2017-18, Bucks 2018-19, Warriors 2019-20, Raptors in Tampa 2020-21,
Clippers at the Intuit Dome 2024-25), or a neutral site (2020 bubble,
Mexico City / London / Paris / Berlin games, NBA Cup knockout games in Las
Vegas). Then computes, per team in date order: `travel_km` (great-circle
distance from the previous venue; season opener from the home arena),
`tz_shift_h` (+ = moved east; handles DST and Arizona), `days_rest`,
`back_to_back`, `km_last_7d`, `km_last_14d` and `games_last_7d`.

Outputs `data/processed/travel_team_games.csv` (join to player-games on
`GAME_ID` + team) and `data/processed/travel_report.md`, which confirms that
every listed neutral-site game was found in the game logs and that every
team-game got a venue.

### 6. Evidence pack

```bash
python -m src.evidence             # figures + PDF summary + 100-row audit sheet
python -m src.evidence --score     # after filling in the audit sheet
```

Outputs in `data/processed/evidence/`: three figures, `evidence_summary.pdf`
and `label_audit.csv`. To audit, mark each row `1` (tier correct) or `0` in the
`correct` column (with the right tier in `correct_tier`), save as CSV, and run
`--score`.

### 7. Player bio (age, height, weight)

```bash
python -m src.ingest.bio
```

One request per season (`LeagueDashPlayerBioStats`), cached in `data/raw/bio/`.
If it fails, the next steps still run without these four features.

### 8. Landmark survival dataset

```bash
python -m src.survival.dataset
```

One row per player-game (**pre-game landmark**: features use only earlier
games). Follow-up lasts up to 30 days and ends at the first of: the next
target injury (event), any other injury (censored), the team's season end,
or the end of the injury labels. Injuries are dated to the player's last game
before the injured-list placement when it is within 14 days (the transaction
usually lags the injury by ~2 days). Also stores `y14` (target injury within
14 days) for the classification baselines, and strict/broad event variants.
Writes `data/processed/survival/landmarks.csv.gz` and `dataset_report.md`
(the descriptive analysis from proposal section 7).

Features (all leakage-safe; tested): minutes and possessions used over the
last 7/14/28 days, games in the last 3/7/14 days, back-to-back appearances,
EWMA minutes (short/long) and acute-to-chronic ratios, consecutive games,
team games missed, season-to-date and since-2016 load, prior injuries,
days since last injury, rest, travel, time-zone change, home/neutral,
playoffs, age, height, weight, years since draft, and an early-reporting-era flag.

### 9. Baseline models

```bash
python -m src.models.baselines
```

Logistic regression and XGBoost (14-day injury classification) and a Cox
model (time-to-event, standard errors clustered by player, adjusted for the
early reporting era, plus a season-stratified refit). Trained on 2016-17 to
2021-22, evaluated on 2022-23: C-index, AUC and Brier at 14 days,
calibration, Kaplan-Meier risk groups, player-bootstrap 95% CIs, and
reference models using one feature family each. Repeated for two
sensitivity analyses (train from 2018-19; exclude 2019-20 and 2020-21).
Outputs in `data/processed/models/`.

`--test` evaluates the sealed test season. Use it **once, at the end of the
project**, after every model choice is final.

If `xgboost` is not installed (on macOS it may also need `brew install libomp`),
scikit-learn's gradient-boosted trees are used instead and the report says so.

### 10. Update 2 evidence pack

```bash
python -m src.models.evidence
```

Writes `fig_cindex.png` (every model's C-index with 95% CI) and
`evidence_summary.pdf` (key numbers + all Update 2 figures) to
`data/processed/models/`.

### 11. Within-player timing analysis and ablations

```bash
python -m src.analysis.within_player
python -m src.analysis.ablations
```

`within_player` fits a Cox model stratified by player-season, so estimates
reflect game-to-game changes within the same player and season (stable traits
such as injury history cancel out). Features are fixed in advance; a
sensitivity check drops each player's first 10 games after any injury.
`ablations` refits the Cox model without each feature family and reports the
drop in validation C-index with paired player-bootstrap CIs.
Outputs in `data/processed/analysis/`.

### 12. Neural survival models

```bash
python -m src.sequence.build            # previous-20-game sequences (~15 s)
python -m src.models.neural --smoke     # ~1 min end-to-end check; run this first
python -m src.models.neural             # all runs, 3 seeds each (~45-60 min on a laptop CPU)
```

DeepSurv (MLP on the tabular features) and Transformer + DeepSurv (previous
games -> Transformer encoder with a [CLS] token -> combined with tabular
features -> risk), both trained with the Cox partial likelihood. Runs: DeepSurv;
Transformer with 20 games and all features; Transformer without the
aggregated workload features (sequence vs. hand-made aggregates); 5 and 10
games (sequence length); DeepSurv without each feature family. Early stopping
uses 10% of training players held out; the validation season is used only for
evaluation and the test season is untouched. Run a subset with e.g.
`--runs deepsurv tf_full --seeds 1`; `--device mps` uses the Apple GPU.
Trained weights are saved for the SHAP phase.

Feature-family ablations of the final model (5-game Transformer), added after
the main runs:

```bash
python -m src.models.neural --runs tf5_ablations    # 6 variants x 3 seeds (~15-30 min on a laptop CPU)
python -m src.analysis.transformer_ablations       # paired drop in validation C-index vs. tf_len5
```

Each variant removes one family everywhere the Transformer sees it: the
tabular features and the matching per-game inputs (workload, schedule, travel);
`tf5_no_workload_summary` removes only the tabular workload features. Results
in `data/processed/analysis/transformer_ablations.md`; a copy is in
`reports/update6/`.

### 13. Compare everything (Update 3 evidence)

```bash
python -m src.models.compare
```

All baselines and neural models on the validation season, with paired
player-bootstrap CIs against the Cox baseline, the DeepSurv ablations, and
`evidence_summary.pdf`. Outputs in `data/processed/update3/`.

### 14. Final evaluation on the test season (run once)

```bash
python -m src.final.evaluate
```

Fixed in Update 3, before the test data were used: the primary comparison is
Cox vs. Transformer + DeepSurv (5 games), C-index on 2023-24 with a paired
player-bootstrap 95% CI. Every model is refit on 2016-17 to 2022-23 with the
settings already used (no tuning), then scored once on 2023-24 and on the
supplementary first half of 2024-25. The script refuses to run a second time.
Outputs (report, predictions, figures, final models) in `data/processed/final/`.

### 15. SHAP explanations

```bash
python -m src.explain.shap_values
```

Explains every held-out prediction. Cox: exact SHAP (linear log-hazard).
Transformer: expected gradients (SHAP's GradientExplainer method) over the
static features, the 5 previous games and their timing, averaged over the 3
seeds; an additivity check is reported. Summaries by feature family, by
previous game, and dependence plots for minutes and injury history.
Outputs in `data/processed/explain/`.

### 16. Dashboard

```bash
python -m src.dashboard.prepare
streamlit run app.py
```

Player view (14-day risk across the season, SHAP drivers of each prediction,
temporal attribution over the last 5 games, previous games, what happened next),
team game-night view, and model results.

### 17. Temporal attribution, event metrics and sensitivity analyses

```bash
python -m src.explain.temporal        # previous games x per-game inputs (from the SHAP values)
python -m src.final.event_metrics     # PR-AUC, precision, recall, F2 at 14 days
python -m src.final.sensitivity       # one-change-at-a-time variants (about 20-30 min)
```

None of these change the final models. Event metrics are computed from the
locked test predictions, flagging a fixed share of player-games (top 5/10/20%)
instead of a tuned threshold. Sensitivity variants (without 2019-20 and 2020-21,
alternative workload windows, smaller and larger Transformers, 20 games) are
refit like the final models and compared with them using paired 95% CIs.
Outputs in `data/processed/explain/` and `data/processed/final/`.

---

## Label definitions

### Tiers (nested: strict ⊂ proxy ⊂ broad)

| Tier | Definition |
|---|---|
| strict | hamstring / calf / Achilles / groin-adductor / quadriceps / hip-flexor + strain, pull, tear or rupture; no contact language |
| proxy | same sites + any soft-tissue complaint (sore, tight, tendinitis, "injury"); no contact language — **primary target** |
| broad | any lower-extremity musculoskeletal injury, contact or not |
| other_injury | upper body, trunk, head |
| non_injury | illness, rest, health-and-safety protocols, personal reasons |
| uncertain | no stated reason (e.g. a bare "placed on IL") |

Contusions and bruises count as contact language, so a bruised quadriceps is
broad-tier, never strict or proxy.

### Episodes

Transactions for the same player belong to one episode until he plays again.
`games_missed` = team games between his last game before onset and his return.
The primary event is a **time-loss** proxy-tier episode (`games_missed ≥ 1`).

### Known issue: reporting change across seasons

Reason-less injured-list placements fall from ~340-420 per season in 2016-18
to almost none by 2023-24, while proxy events rise. Early seasons appear to
record many injuries without a reason, so the trend reflects record-keeping
rather than injury risk. Handling: an early-reporting-era indicator in every
model, a season-stratified Cox refit, and a sensitivity analysis trained on
2018-19 onward.

## Next steps

- Final report (IEEE format) and presentation
- Supplementary labels for 2024-26 from official NBA injury reports
