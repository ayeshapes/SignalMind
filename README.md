# SignalMind

SignalMind forecasts hourly traffic volume on westbound I-94 between Minneapolis and St Paul, 1, 3, 6, 12 and 24 hours ahead, with an 80% prediction interval. It is trained on the UCI Metro Interstate Traffic Volume dataset (48,204 hourly records, October 2012 to September 2018). The main model is LightGBM, with one model per horizon plus 10th and 90th percentile quantile models for the interval. Data is always split by time (train to the end of 2016, validation 2017, test January to September 2018), models are chosen on validation only, and every model is compared with simple baselines using a paired block bootstrap. LightGBM beats the best baseline (the historical average for that weekday and hour) at every horizon. The forecasts then drive a simulated adaptive traffic signal: each hour's 1-hour forecast sets the cycle length and green split with Webster's method, replacing a constant 60-second plan. In simulation this cuts average delay by 23% against fixed timing. The forecasts are served through a FastAPI service and a Streamlit dashboard.

## Results

Test period: 2018-01-01 to 2018-09-30. Errors are in vehicles per hour (lower is better). Final models were refit on train plus validation before scoring on test.

| Horizon | Val MAE | Test MAE | Test RMSE | Test R² | Test WAPE | Baseline test MAE (historical average) | 80% interval coverage | Bootstrap verdict |
|---|---|---|---|---|---|---|---|---|
| 1 h | 148.7 | 138.3 | 221.1 | 0.987 | 0.042 | 271.0 | 0.72 | LightGBM better |
| 3 h | 190.3 | 183.8 | 309.9 | 0.975 | 0.055 | 271.0 | 0.71 | LightGBM better |
| 6 h | 202.3 | 199.3 | 346.6 | 0.969 | 0.060 | 271.1 | 0.69 | LightGBM better |
| 12 h | 212.4 | 214.3 | 387.0 | 0.962 | 0.065 | 271.9 | 0.74 | LightGBM better |
| 24 h | 214.7 | 223.9 | 406.1 | 0.958 | 0.067 | 272.4 | 0.80 | LightGBM better |

Source: `results/part2_horizons.md` and `results/part2_compare.json`.

What each improvement step bought (24 h validation MAE):

| Step | Change | Validation MAE |
|---|---|---|
| 1 | LightGBM, basic features | 221.4 |
| 2 | Rich feature set | 224.1 (slightly worse) |
| 3 | Rich features plus Optuna-tuned parameters | 214.7 |

Drift check on the test year: PSI of traffic volume between training and test is 0.015 (stable). 7 of 39 test weeks have an error above 1.5 times the validation MAE, all linked to snowstorms or holidays. See `notes.md` for the full log, error analysis and SHAP notes, and the project report in [docs/WRITEUP.md](docs/WRITEUP.md).

## Dynamic signal timing (simulation)

Fixed-time signals run the same plan all day. SignalMind uses the 1-hour forecast to set a new plan every hour (Webster's method: cycle length from total demand, green split in proportion to each approach's demand) and compares it with a fixed 60-second, equal-green plan on every usable test hour of 2018 (6,334 hours). All plans are scored against the actual demand of that hour.

| Plan | Average delay (s per vehicle) | Oversaturated hours |
|---|---|---|
| Fixed time (60 s, equal greens) | 38.9 | 17.7% |
| Adaptive, from the forecast | **29.9** | 1.9% |
| Best possible (knows actual demand) | 29.5 | 1.8% |

The adaptive plan saves 9.0 s per vehicle (23%) and comes within 0.4 s of a plan that knows the true demand. Run it with `python scripts/signal_demo.py` (try `--scale 0.15` and `--scale 0.35`); results go to `results/part6_signal.csv` and `results/part6_delay_by_hour.png`.

**This is a simulation, not a real controller.** The sensor is on a freeway, not at a junction, so its volume is scaled (25% reaches the junction) and split into two invented approaches. Other assumptions: 1,800 vehicles per hour of green per approach, 4 s lost time per phase, cycle 40 to 120 s, 7 s minimum green, two-term Webster delay. At the busiest peak hours many plans are oversaturated, where the delay formula understates delay, so peak-hour numbers are not reliable. See `notes.md` for the full results at three demand levels.

The dashboard's **Signal timing** tab shows the fixed and adaptive plans side by side for any chosen hour, with the delay saved:

![Signal timing tab](docs/signal.png)

## Screenshots

Forecast tab (5 June 2018, 5 pm):

![Forecast tab](docs/forecast.png)

Where it fails tab (errors for the selected time):

![Where it fails tab](docs/errors.png)

## Install and run

Python 3.10 or newer is required (3.11 recommended, used for the results above). Run every command from the project root.

```bash
git clone <your-repo-url> signalmind
cd signalmind
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt    # or requirements.lock.txt for the exact versions used
pip install -e .
```

The data download is automatic. If it fails, download `Metro_Interstate_Traffic_Volume.csv.gz` from https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume, put it in `data/raw/`, and run the prepare step again.

Full run order:

```bash
python scripts/prepare_data.py                      # clean hourly data and split sizes
python -m pytest -q                                 # includes the leakage tests
python scripts/train_baselines.py --horizon 1       # Part 1 baselines
python scripts/train_baselines.py --horizon 24
python scripts/train_baselines.py --horizon 24 --feature-set rich --tag part2_rich
python scripts/tune_lgbm.py --horizon 1 --trials 20 # Optuna tuning (also 3, 6, 12, 24)
python scripts/tune_lgbm.py --horizon 24 --trials 20
python scripts/train_multi_horizon.py               # final models, intervals, bootstrap
python scripts/error_analysis.py 24
python scripts/error_analysis.py 1
pip install shap && python scripts/explain.py       # optional SHAP chart
python scripts/monitor_drift.py 24
python scripts/signal_demo.py                      # fixed vs forecast-driven signal timing
```

Serve and view:

```bash
uvicorn app.main:app                # terminal 1: API at http://127.0.0.1:8000/docs
streamlit run dashboard/app.py      # terminal 2: dashboard at http://localhost:8501
curl "http://127.0.0.1:8000/forecast?as_of=2018-06-05T12:00:00"
```

Set `SIGNALMIND_API` if the API runs on another address. API endpoints: `GET /health`, `GET /metrics`, `GET /forecast?as_of=<time>` (replays a stored hour) and `POST /predict` (your own 200+ hourly records).

Not run for this release: the deep learning comparison (`train_deep.py`, `compare_deep_vs_gbm.py`, needs `requirements-deep.txt`) and the graph model (`train_gnn.py`).

## Project layout

```
signalmind/
  pyproject.toml  requirements.txt  requirements-deep.txt  requirements-api.txt
  requirements.lock.txt  config.yaml  Dockerfile  .github/workflows/ci.yml
  src/signalmind/   config  data  features  metrics  models  stats  deep  serving  signal
  scripts/          prepare_data  train_baselines  tune_lgbm  train_multi_horizon
                    error_analysis  explain  monitor_drift  train_deep
                    compare_deep_vs_gbm  train_gnn  signal_demo
  tests/            conftest  test_features  test_stats  test_api  test_signal
  app/              FastAPI service (main.py)
  dashboard/        Streamlit app (app.py)
  docs/             screenshots
  data/  models/  results/      generated locally, git-ignored
  notes.md  README.md  MODEL_CARD.md
```

`config.yaml` holds the seed (42), the split dates and the horizons. The pipeline is reproducible: a clean re-run gives identical results.

## Dataset

Hogue, J. (2019). Metro Interstate Traffic Volume [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B

## Limitations

- One sensor only: forecasts apply to a single westbound I-94 station and do not transfer to other roads.
- Historical replay, not live traffic: the API and dashboard replay stored 2012 to 2018 data.
- Snowstorms are missed: the dataset's snow column is almost always zero (31 snowy hours in total), so the biggest errors fall on the January, March and April 2018 storms.
- Holidays are under-learned: only 35 holiday days in training, so holiday error at 24 h (MAE 611) is almost three times the overall error.
- Intervals run slightly narrow at 1 to 12 h (coverage 0.69 to 0.74 against a target of 0.80).
- A long data gap (August 2014 to June 2015) is dropped, not filled, so training has fewer 2014 to 2015 hours.
- The signal-timing results are a simulation on an invented junction built from a freeway sensor; they are not real-world signal gains.
- Not a traffic management or signal-control system; for research and demonstration only.
