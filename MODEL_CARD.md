# Model card: SignalMind traffic volume forecaster v0.1.0

## Model details

- **What it does:** forecasts hourly traffic volume (vehicles per hour) 1, 3, 6, 12 and 24 hours ahead, with an 80% prediction interval.
- **Model type:** LightGBM gradient boosting, one model per horizon (direct strategy). Two extra LightGBM quantile models per horizon (10th and 90th percentile) give the interval.
- **Features:** only information known at the forecast origin time: recent and lagged volumes (including the same hour last week and yesterday), rolling means and standard deviations, a 1-hour difference, 6-hour rain, temperature, clouds, and calendar facts about the target hour (hour, weekday, weekend, holiday, with sine and cosine encodings).
- **Tuning:** Optuna, 20 trials per horizon, expanding-window cross-validation inside the training period only.
- **Final fit:** refit on train plus validation before scoring on test. Random seed 42.
- **Version:** 0.1.0, December 2026.

## Intended use

Research, teaching and demonstration of a leakage-safe time-series forecasting workflow: baselines first, time-based splits, statistical comparison, calibrated intervals and error analysis. Suitable for replaying historical forecasts in the included API and dashboard, and for a simulated comparison of fixed-time and forecast-driven (adaptive) signal timing.

## Data

- **Source:** Hogue, J. (2019). Metro Interstate Traffic Volume [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B
- **Sensor:** one MnDOT station on westbound I-94 between Minneapolis and St Paul, Minnesota.
- **Period:** 2012-10-02 09:00 to 2018-09-30 23:00, 48,204 raw hourly records with weather and holiday fields.
- **Cleaning:** duplicate timestamps averaged to one row per hour (52,551 hours on the full hourly index). Gaps of up to 3 hours in volume are interpolated; longer gaps are left missing and dropped, not invented. The largest gap runs from 2014-08-08 to 2015-06-11 (7,386 hours). Impossible temperatures (below 200 K) and one extreme rain value are treated as missing.

## Splits

Always by the target time, never random, so no training target falls in validation or test. Checked by the leakage tests in `tests/test_features.py`.

| Split | Period | Samples (1 h horizon) |
|---|---|---|
| Train | up to 2016-12-31 23:00 | 23,478 |
| Validation | 2017 | 8,645 |
| Test | 2018-01-01 to 2018-09-30 | 6,517 |

## Metrics per horizon

Test period, vehicles per hour. The baseline is the best simple model on validation, the historical average for that weekday and hour. The verdict comes from a paired block bootstrap with 24-hour blocks; a negative difference means LightGBM's error is smaller.

| Horizon | Val MAE | Test MAE | Test RMSE | Test R² | Test WAPE | Baseline test MAE | Mean difference (95% CI) | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 h | 148.7 | 138.3 | 221.1 | 0.987 | 0.042 | 271.0 | −132.6 (−154.4 to −108.7) | LightGBM better |
| 3 h | 190.3 | 183.8 | 309.9 | 0.975 | 0.055 | 271.0 | −87.2 (−103.6 to −67.6) | LightGBM better |
| 6 h | 202.3 | 199.3 | 346.6 | 0.969 | 0.060 | 271.1 | −71.7 (−85.2 to −54.6) | LightGBM better |
| 12 h | 212.4 | 214.3 | 387.0 | 0.962 | 0.065 | 271.9 | −57.6 (−70.1 to −41.4) | LightGBM better |
| 24 h | 214.7 | 223.9 | 406.1 | 0.958 | 0.067 | 272.4 | −48.5 (−61.1 to −31.9) | LightGBM better |

The main metric is MAE. MAPE is not used because volume can be close to zero at night.

## Interval coverage

Share of test hours whose actual volume falls inside the 80% interval (target 0.80):

| 1 h | 3 h | 6 h | 12 h | 24 h |
|---|---|---|---|---|
| 0.72 | 0.71 | 0.69 | 0.74 | 0.80 |

The intervals are slightly too narrow at 1 to 12 hours. Treat them as indicative, not guaranteed.

## Downstream use: simulated adaptive signal timing

The 1-hour forecast feeds a Webster signal plan for an invented two-approach junction (25% of freeway volume, split 60/40 in the rush hours). Over 6,334 test hours of 2018 it gives an average delay of 29.9 s per vehicle against 38.9 s for a fixed 60 s plan (23% less), within 0.4 s of a plan that knows the true demand. This is a simulation with stated assumptions (see `notes.md`), not a measured or real-world gain, and at oversaturated peak hours the delay estimates are not reliable.

## Known failure cases

From the error analysis on the 2018 test period (`notes.md`):

- **Snowstorms:** 7 of the 10 worst 24-hour errors fall on three storm days (22 January, 5 March and 14 April 2018). The model forecast normal traffic of 4,900 to 6,000 vehicles per hour when the actual volume was 1,400 to 2,000, with errors up to 4,100. The dataset's snow field is almost always zero (31 snowy hours in total), so the model cannot see snow.
- **Holidays:** holiday-hour MAE at 24 hours is 611, against 224 overall. 4 July 2018 was forecast like a normal weekday rush hour. Training has only 35 holiday days.
- **Rush hours:** error peaks at 7 to 8 am and 4 to 5 pm (MAE about 350 at 24 hours), and is highest on Mondays and Saturdays, driven largely by the storm days.
- **Sudden incidents and late-night surges at 1 hour:** sharp mid-day drops and unexpected 10 to 11 pm surges, probably incidents, events or detours (not confirmed).
- **Drift:** no shift in the volume distribution (PSI 0.015), but 7 of 39 test weeks have an error above 1.5 times the validation MAE, all tied to the events above.

## Must not be used for

- **Not a live traffic system.** It replays stored 2012 to 2018 data and has never been tested on live feeds.
- **Not a signal controller.** The signal-timing results are a simulation. The model must not be used to set real traffic signal timings or make any real-world traffic control decision.
- **Not for other roads or directions.** It was trained on one westbound freeway sensor and does not transfer.
- **Not for safety-critical or operational decisions,** including incident response, road closures or emergency planning, especially in snow or on holidays, where it is known to fail.
