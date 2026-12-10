# SignalMind: Developer A task log

## T1. Install Python and Git (2026-12-10)
Environment: Claude's cloud workspace (Linux), used instead of your PC.
- python3.11 --version -> Python 3.11.18 (used for the project; matches CI)
- git --version -> git version 2.43.0
- CHECK Python >= 3.10: PASS
- CHECK git prints a version: PASS
- Nothing installed globally with pip.
- Commit: none (the repo is created in T2).

## T2. Create the project, git repo and venv (2026-12-10)
- mkdir signalmind && cd signalmind
- git init (branch main) -> signalmind/.git created
- python3.11 -m venv .venv -> signalmind/.venv created
- source .venv/bin/activate -> prompt shows (.venv), python is 3.11.18 inside the venv
- CHECK .git and .venv exist: PASS
- CHECK venv activates: PASS
- .venv is not committed (no commit made yet; .gitignore arrives with Drop 1 and ignores .venv/).
- OPTIONAL GitHub remote: skipped for now, needed by T22.
- Zip note: .venv is left out of every zip because it only works on the machine that built it. Recreate it with: python -m venv .venv

## T3. Create the data and output folders (2026-12-10)
- mkdir -p data/raw data/processed models results
- CHECK all four folders exist under signalmind/: PASS
- Drop 1 status: the zip from Developer B covers Drop 1's project files (pyproject.toml, requirements*.txt, config.yaml, .gitignore) but is missing signalmind/features.py, which prepare_data.py imports, plus the Part 1 training script and tests. T4 can install it; T5 will fail until B sends the missing files.

## T4. Take Drop 1 and install (2026-12-10)
- Unzipped Developer B's zip into signalmind/, merging folders (config.yaml came with it, as allowed for Drop 1).
- python -m pip install --upgrade pip; pip install -r requirements.txt; pip install -e .
- python -c "import lightgbm, sklearn, pandas; print('ok')" -> ok
- python -m pytest -q -> 3 passed, 3 skipped, 0 failed (API tests skip until models and data exist). One harmless deprecation warning from starlette about httpx.
- CHECK import prints ok: PASS
- CHECK pytest has no failures: PASS
- Commit: "Code drop 1" (70007a9)
- Warning for T5/T7: the drop has no signalmind/features.py, no scripts/train_baselines.py, and no leakage test (tests/test_features.py). pytest passes only because those tests are not there yet.

## Drop 1 update and optuna (2026-12-10)
- Merged Developer B's updated zip (features, metrics, models, stats, deep modules; all training scripts; conftest, test_features, test_stats). Kept our config.yaml.
- pytest -q -> 7 passed, 3 skipped, 0 failed (leakage tests in test_features.py now run and pass).
- Commit: "Code drop 1 (update from Developer B)"
- At the user's request, Developer A added optuna to requirements.txt (B's file; exception approved by the user). optuna 5.1.0 installed, pytest still 7 passed, 3 skipped.
- Commit: "Add optuna to requirements"
- Diff to send Developer B so the fix survives the next drop:
    --- a/requirements.txt
    +++ b/requirements.txt
    @@ -15 +15,2 @@
     ruff
    +optuna

## T5. Prepare the data and check the splits (2026-12-10)
- The UCI download is blocked from Claude's workspace, so the guide's fallback was used: Metro_Interstate_Traffic_Volume.csv.gz (uploaded by the user) placed in data/raw/.
- python scripts/prepare_data.py output:
```
raw rows: 48204
duplicate timestamps: 7629
index range: 2012-10-02 09:00:00 -> 2018-09-30 23:00:00 (52551 hours)
observed hours per year:
date_time
2012    2103
2013    7294
2014    4501
2015    3593
2016    7838
2017    8713
2018    6533
8 largest gaps:
                start                 end  hours
0 2014-08-08 02:00:00 2015-06-11 19:00:00   7386
1 2013-10-27 02:00:00 2013-11-06 03:00:00    242
2 2015-06-14 21:00:00 2015-06-19 17:00:00    117
3 2014-04-29 09:00:00 2014-05-04 04:00:00    116
4 2015-10-23 12:00:00 2015-10-27 07:00:00     92
5 2014-07-27 17:00:00 2014-07-30 08:00:00     64
6 2013-08-31 01:00:00 2013-09-01 22:00:00     46
7 2015-06-22 19:00:00 2015-06-24 03:00:00     33
samples per split at horizon 1:
  train: 23478
  val: 8645
  test: 6517
wrote data/processed/hourly.parquet
```
- CHECK raw rows 48,204, index 2012-10-02 to 2018-09-30: PASS
- CHECK long gaps around 2014-2015 (largest 2014-08-08 to 2015-06-11, 7,386 h): PASS, normal
- CHECK each split in the thousands (train 23,478 / val 8,645 / test 6,517): PASS. config.yaml unchanged.
- Test period: 2018-01-01 00:00 to 2018-09-30 23:00 (after val_end 2017-12-31 23:00). Example for T18: 2018-06-05T12:00:00.
- Commit: none (T6 commits Part 0).

## T6. Commit Part 0 (2026-12-10)
- git add . && git commit -m "Part 0: project setup and data preparation"
- CHECK git log shows the commit: PASS
- CHECK data/ is ignored: PASS (git check-ignore data/ matches; no data files staged)

## T7. Run the tests, including the leakage check (2026-12-10)
- python -m pytest -q -> 7 passed, 3 skipped, 0 failed
- Leakage tests in tests/test_features.py (future volume does not change past features; no train target reaches validation): PASS
- Skipped: the 3 API tests (need models/lgbm_h1.joblib, created in Part 2)
- CHECK no failures: PASS
- Commit: none needed for this task.

## T8. Train baselines at 1 h and 24 h (2026-12-10)
- python scripts/train_baselines.py --horizon 1 (about 20 s)
```
                        val_mae  test_mae
model                                    
lightgbm                  149.8     144.5
hist_gradient_boosting    152.4     147.1
random_forest             157.9     151.7
ridge                     220.1     208.6
historical_average        283.7     277.2
seasonal_naive_week       302.2     338.1
persistence               596.0     588.8
best by validation MAE: lightgbm
```
- python scripts/train_baselines.py --horizon 24
```
                        val_mae  test_mae
model                                    
lightgbm                  221.4     230.1
hist_gradient_boosting    222.2     226.9
random_forest             225.9     241.7
historical_average        283.3     279.1
seasonal_naive_week       299.1     338.5
ridge                     316.3     339.2
persistence               549.4     564.8
best by validation MAE: lightgbm
```
- Files: 14 models in models/ (7 per horizon) and results/part1_h1 and part1_h24 .csv/.md/_plot.png: all present
- CHECK both runs finish and files exist: PASS
- Commit: none (T9 commits Part 1).

## T9. Review results, write notes.md (2026-12-10)
- Read results/part1_h1.md, part1_h24.md and both plots. The 24 h plot shows LightGBM tracking the daily and weekly cycle closely, with the largest misses on rush-hour peaks.
- CHECK at 24 h tree models clearly beat persistence (221-226 vs 549) and are at least as good as historical average (283): PASS
- CHECK at 1 h persistence strong: DOES NOT HOLD AS EXPECTED, but not a bug. Persistence MAE 596.0 is exactly the mean absolute hour-to-hour change in the validation data (597.0, computed independently). The guide's expectation does not fit this freeway's sharp rush-hour swings.
- CHECK R2 near 1.0 at 24 h: LightGBM val R2 0.968. Not a leakage sign: the historical average alone gets 0.947 because of the strong daily cycle, and the leakage tests pass.
- notes.md created with the three sentences.
- LightGBM 24 h validation MAE (for T10): 221.4
- Commit: for the user to run (see the T9 reply).

## T10 (guide T11). Richer features (2026-12-10)
- Drop 2 code was already installed with B's updated zip, so T10's install step was not needed; the log table was created in notes.md with row 1 = 221.4.
- python scripts/train_baselines.py --horizon 24 --feature-set rich --tag part2_rich
```
                        val_mae  test_mae
model                                    
hist_gradient_boosting    223.5     240.5
lightgbm                  224.1     238.4
random_forest             225.2     243.0
historical_average        293.4     287.7
seasonal_naive_week       298.3     339.5
ridge                     313.6     334.6
persistence               546.9     566.3
best by validation MAE: hist_gradient_boosting
```
- CHECK LightGBM val MAE improves or not worse: NOT MET (221.4 -> 224.1). Logged as a finding, as the guide says.
- notes.md: log row 2 added.
- Commit: none for this task.

## T12. Tune LightGBM with Optuna (2026-12-10)
- python scripts/tune_lgbm.py --horizon 1 --trials 20 (about 3 min) -> results/best_params_h1.json, CV MAE 173.9
- python scripts/tune_lgbm.py --horizon 24 --trials 20 (about 3 min) -> results/best_params_h24.json, CV MAE 268.6
- Optional, done because runs were fast: horizons 3, 6, 12 -> CV MAE 237.4, 258.2, 270.7
- CV MAE is expanding-window cross-validation inside the training period only, so it is not comparable with the validation MAE in the log.
- CHECK both JSON files exist: PASS (all five exist)
- Commit: none for this task.

## T13. Multi-horizon models, intervals and statistics (2026-12-10)
- python scripts/train_multi_horizon.py (about 1 min)
```
h=1: test MAE 138.3, vs historical_average: A better
h=3: test MAE 183.8, vs historical_average: A better
h=6: test MAE 199.3, vs historical_average: A better
h=12: test MAE 214.3, vs historical_average: A better
h=24: test MAE 223.9, vs historical_average: A better
```
| horizon | val_mae | test_mae | test_rmse | test_r2 | test_wape | baseline | baseline_val_mae | baseline_test_mae | coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 148.709 | 138.344 | 221.069 | 0.987 | 0.042 | historical_average | 293.489 | 270.991 | 0.721 |
| 3 | 190.296 | 183.801 | 309.921 | 0.975 | 0.055 | historical_average | 293.705 | 271.011 | 0.708 |
| 6 | 202.276 | 199.343 | 346.601 | 0.969 | 0.060 | historical_average | 293.837 | 271.083 | 0.694 |
| 12 | 212.380 | 214.252 | 387.029 | 0.962 | 0.065 | historical_average | 293.433 | 271.894 | 0.737 |
| 24 | 214.712 | 223.862 | 406.126 | 0.958 | 0.067 | historical_average | 293.363 | 272.395 | 0.797 |

- CHECK five rows, error grows with horizon: PASS (val 148.7, 190.3, 202.3, 212.4, 214.7)
- CHECK interval_coverage_80 roughly 0.70-0.90: MOSTLY. 0.721, 0.708, 0.694, 0.737, 0.797; 6 h is just under 0.70, intervals slightly narrow at short horizons.
- CHECK part2_compare.json: 'A better' vs historical_average at all five horizons (best baseline on validation is historical_average, not persistence).
- notes.md: log row 3 = 214.7
- Commit: none for this task.

## T14. Error analysis (2026-12-10)
- python scripts/error_analysis.py 24 -> MAE all 223.9, rain 203.3, snow n/a, holiday 610.6
- python scripts/error_analysis.py 1 -> MAE all 138.3, rain 125.5, snow n/a, holiday 168.5
- Files: results/error_analysis_h24.png, error_analysis_h1.png, worst_errors_h24.csv, worst_errors_h1.csv: all present
- Looked up the dates of the ten worst errors (three 2018 snowstorms: 22 Jan, 5 Mar, 14 Apr; plus 4 July).
- notes.md: five bullets added.
- CHECK files exist and five bullets written: PASS
- Commit: none for this task (T16 commits Part 2).

## T15. SHAP explanation (2026-12-10)
- pip install shap (0.51.0, installed in the venv only; not added to requirements.txt)
- python scripts/explain.py -> wrote results/shap_h24.png from 2000 rows
- CHECK PNG exists: PASS
- notes.md: short SHAP paragraph added.
- Commit: none for this task.

## T16. Finish Part 2 (2026-12-10)
- python -m pytest -q -> 10 passed, 0 skipped, 0 failed (the 3 API tests now run because the models and data exist)
- notes.md has the improvement log (3 rows) and the five error-analysis bullets: PASS
- 2.6 improvement experiments not started, as instructed.
- Commit: for the user to run: git add . && git commit -m "Part 2: tuning, multi-horizon models, intervals, error analysis"

## T17. Drop 4 and the API tests (2026-12-10)
- No new drop: Developer B's updated zip (installed before T5) already contains the Drop 4 code (app/, dashboard/, tests/test_api.py). app/ and tests/test_api.py match it exactly.
- Recipe D: pip install -r requirements.txt; pip install -e . (nothing new to install)
- python -m pytest -q -> 10 passed, 0 skipped, 0 failed
- CHECK the three API tests passed, not skipped: PASS (test_health_lists_models, test_empty_history_gives_422, test_unknown_time_gives_404)
- Commit: for the user to run. No code changed, so the commit holds only this log entry.

## T18. Run the API and check /forecast (2026-12-10)
- uvicorn app.main:app (port 8000). /docs -> HTTP 200. /health -> status ok, horizons [1, 3, 6, 12, 24], data_loaded true
- curl "http://127.0.0.1:8000/forecast?as_of=2018-06-05T12:00:00":

| horizon | target time | forecast | 80% interval | actual |
|---|---|---|---|---|
| 1 h | 2018-06-05 13:00 | 5,199 | 5,075 to 5,446 | 5,285 |
| 3 h | 2018-06-05 15:00 | 6,023 | 5,895 to 6,119 | 6,102 |
| 6 h | 2018-06-05 18:00 | 4,508 | 4,224 to 4,728 | 4,582 |
| 12 h | 2018-06-06 00:00 | 606 | 538 to 754 | 663 |
| 24 h | 2018-06-06 12:00 | 5,117 | 4,815 to 5,363 | 5,098 |

- CHECK five forecasts, lower <= forecast <= upper, actual filled in: PASS (all five actuals also fall inside their intervals)
- Server stopped after the check.
- Commit: for the user to run: git add . && git commit -m "Part 4: FastAPI service"

## T19. Dashboard (2026-12-10)
- Terminal 1: uvicorn app.main:app; Terminal 2: streamlit run dashboard/app.py (port 8501). Driven with a headless Chrome browser.
- CHECK changing date and hour updates the view: PASS. Hour 8 -> 17 and date 2018-09-01 -> 2018-06-05 both changed the "Forecast made as of" time, chart and table.
- CHECK actual near forecast, intervals plausible: PASS. On 2018-06-05 17:00 all five actuals are close to the forecasts; 4 of 5 inside the 80% interval (24 h actual 6,637 just above the upper bound 6,549).
- CHECK "Model quality" tab: PASS (shows the part2_horizons metrics table from /metrics).
- CHECK "Where it fails" tab: works, but differs from the guide: it shows the errors for the selected time (bar chart plus table), not the overall error_analysis_h24.png. Also the Forecast tab shows a chart and a table, not five forecast cards. Both are design differences in Developer B's dashboard, not failures.
- Screenshots: docs/forecast.png and docs/errors.png
- Servers stopped after the check.
- Commit: for the user to run: git add . && git commit -m "Part 5: Streamlit dashboard"

## T20. Drop 5, lint, tests and a clean re-run (2026-12-10)
- No new drop: the Drop 5 files (signal timing, CI, Docker, drift script) came with Developer B's updated zip and were already installed. Recipe D install re-run: nothing new.
- ruff check . -> All checks passed!
- python -m pytest -q -> 10 passed, 0 failed
- Clean re-run: deleted data/processed/ and models/lgbm_h*.joblib, then python scripts/prepare_data.py (same 48,204 rows and splits 23,478 / 8,645 / 6,517) and python scripts/train_multi_horizon.py
- CHECK clean re-run reproduces part2_horizons.md: PASS, identical to the earlier file (max difference 0.0), so the pipeline is fully reproducible with seed 42.
- Commit: for the user to run: git add . && git commit -m "Code drop 5"

## T21. Lock dependencies (2026-12-10)
- pip freeze --exclude-editable > requirements.lock.txt (72 packages, Python 3.11)
- --exclude-editable leaves out the local "-e signalmind" line, which only points at Claude's workspace path and would break on another machine.
- Includes shap 0.51.0 (installed in T15) and optuna 5.1.0.
- Windows check: no Linux-only packages (no uvloop, no NVIDIA or triton libraries). Windows-only helpers such as colorama are not listed but pip adds them automatically when installing from the file. Use Python 3.11 on Windows to match.
- Commit: for the user to run: git add requirements.lock.txt && git commit -m "Lock dependency versions"

## T22. Push and CI (2026-12-10)
- Push is done by the user from D:\AI Project\signalmind.
- CI dry run in Claude's workspace: copied only the files git would push (no data/, models/, results/, .venv), fresh Python 3.11 venv, then exactly the CI steps: pip install -r requirements.txt; pip install -e .; ruff check .; python -m pytest -q
- Result: ruff "All checks passed!"; pytest 7 passed, 3 skipped (the API tests, as intended), 0 failed. CI should be green.
- Note: Developer B's .gitignore ignores results/, so the results files will not be on GitHub (the guide expected them to be committed). The README results table (T24) covers this.

## T23. Drift monitoring (2026-12-10)
- python scripts/monitor_drift.py 24
- PSI training vs test volume: 0.0146 (below 0.1: stable)
- Weeks above 1.5 x validation MAE (214.7): 7 of 39 (worst: week ending 2018-04-15, ratio 2.45)
- Note: the week ending 2018-04-01 has only 16 hours of data (gap).
- notes.md: drift section added.
- Commit: for the user to run: git add . && git commit -m "Part 7: drift monitoring notes"

## T24. README.md (2026-12-10)
- README.md written with: summary; results table (from results/part2_horizons.md and part2_compare.json); improvement log; drift; the two screenshots (docs/forecast.png, docs/errors.png); install and run (Appendix A order, Windows and Linux activation, data fallback); serve and view; project layout; dataset citation; limitations.
- All numbers come from this project's own results files and notes.md.
- Commit: for the user to run: git add README.md && git commit -m "Add README"

## T25. MODEL_CARD.md (2026-12-10)
- MODEL_CARD.md written with: model details; intended use; data (source, sensor, period, cleaning); splits with sample counts; metrics per horizon with bootstrap mean differences, 95% CIs and verdicts; interval coverage; known failure cases; must-not-be-used-for.
- All numbers from results/part2_horizons.md, results/part2_compare.json, notes.md and the T5 printout.
- Commit: for the user to run: git add MODEL_CARD.md && git commit -m "Add model card"

## T26. Write-up (2026-12-10)
- docs/WRITEUP.md: project report covering the problem; data and cleaning decisions; the leakage-safe split; baselines first; the improvement log; deep learning (X1 not done, stated); error analysis and drift; signal demo (X2 not done, stated); serving; limitations; next steps.
- Linked from README.md (Results section).
- Commit: for the user to run: git add docs/WRITEUP.md README.md && git commit -m "Add project write-up"

## T27. Final definition-of-done check (2026-12-10)
- Fresh-clone dry run: copied only the files git tracks (no data/, models/, results/, .venv) to a new folder, new Python 3.11 venv, followed the README.
- pip install -r requirements.lock.txt; pip install -e .: OK
- prepare_data.py (with the README's manual data fallback): 48,204 rows, splits 23,478 / 8,645 / 6,517: same as T5
- ruff check .: All checks passed!; pytest before training: 7 passed, 3 skipped
- tune_lgbm.py h1 and h24, then train_multi_horizon.py: test MAE 138.3 at 1 h and 223.9 at 24 h, identical to the reported results. 3, 6 and 12 h differ slightly (182.9, 199.0, 209.7 vs 183.8, 199.3, 214.3) because this dry run only tuned 1 h and 24 h, as in the short command list; the reported results tuned all five.
- pytest after training: 10 passed, 0 failed
- Definition of done: fresh clone follows the README PASS; pytest passes PASS; CI green PASS in dry run (user to confirm on GitHub); write-up exists PASS (docs/WRITEUP.md)
- Tag and push: for the user to run.

## X2. Signal-timing demo (2026-12-10)
- python -m pytest -q tests/test_signal.py -> 3 passed
- python scripts/signal_demo.py --scale 0.25 / 0.15 / 0.35 (final results files are from the default 0.25)
- Default scale: fixed 38.9 s/veh, adaptive (forecast) 29.9, oracle 29.5; oversaturated hours fixed 17.7%, adaptive 1.9%, oracle 1.8%
- CHECK oracle at least as good as forecast, forecast close to oracle: PASS
- CHECK share_hours_oversaturated: low for adaptive at 0.25; high at 0.35 (31.6% to 45.7%), so 0.35 delays are not quoted
- Files: results/part6_signal.csv, results/part6_delay_by_hour.png
- notes.md: Part 6 section with results and every assumption.
- Dashboard: added a "Signal timing" tab to dashboard/app.py (Developer B's file; edit approved by the user on 2026-12-10). For the chosen hour it builds the fixed plan and the adaptive (Webster, from the 1-hour forecast) plan, plus the best possible plan when actual traffic is known, and shows cycle, greens, delay and delay saved. A sidebar slider sets the junction share (default 0.25). Uses B's signalmind.signal functions; no other file changed.
- Checks: ruff check . passed, ruff format clean, pytest 10 passed; tab tested in a headless browser for 2018-06-05 17:00 (fixed 26.1 s/veh, adaptive 19.3, saved 6.8 = 26%), no errors.
- Screenshot: docs/signal.png. README, MODEL_CARD.md and docs/WRITEUP.md updated, all labelled as simulation.
- Diff for Developer B: dashboard_signal_tab.diff (send it so the next drop keeps the tab).
- Commit: for the user to run (see reply).
