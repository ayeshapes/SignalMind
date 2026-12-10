# SignalMind notes

## Part 1: baselines

LightGBM won on validation at both horizons, with a validation MAE of 149.8 vehicles per hour at 1 h and 221.4 at 24 h. It beat the best simple baseline, the historical average (283.7 at 1 h and 283.3 at 24 h), by 133.9 (47%) at 1 h and by 61.9 (22%) at 24 h. The surprise was that persistence was the weakest model at both horizons (MAE 596.0 at 1 h): traffic on I-94 rises and falls by hundreds of vehicles from one hour to the next around the rush hours, so "same as now" misses badly, which I confirmed by computing the mean absolute hour-to-hour change in the validation year directly (597).

## Part 2: improvement log (24 h, validation MAE)

| step | change                                     | validation MAE |
|------|--------------------------------------------|----------------|
| 1    | Part 1 LightGBM, basic features, 24 hours  | 221.4          |
| 2    | Rich feature set (more lags, rolling stats, 1 h diff, 6 h rain, sin/cos hour and weekday) | 224.1 (worse by 2.7) |
| 3    | Rich features plus Optuna-tuned parameters (train_multi_horizon) | 214.7 (best so far, 6.7 better than step 1) |

Step 2 finding: the rich features did not help LightGBM at 24 h (+1.2% MAE). The extra short-term features mostly describe the next hour, not tomorrow. Note that the rich set uses longer lags, so it drops some early rows and the samples are not identical (the historical average also moved, 283.3 to 293.4); the comparison is close but not exact.

Step 3 finding: tuning more than made up for the rich-feature loss. 80% interval coverage on test is 0.72, 0.71, 0.69, 0.74 and 0.80 for 1, 3, 6, 12 and 24 h, so the intervals are a little too narrow at the shorter horizons (6 h is just under 0.70). LightGBM beats the historical average at every horizon in the paired block bootstrap (all 'A better').

## Part 2: error analysis (when the model is wrong)

- **Snowstorms cause the biggest 24 h misses.** Seven of the ten worst 24 h errors fall on three storm days: the 22 January 2018 Twin Cities heavy-snow storm, the 5 March 2018 storm and the 14 April 2018 record April blizzard. Traffic fell to 1,400 to 2,000 vehicles per hour against forecasts of 4,900 to 6,000 (errors up to 4,100). The model could not see these coming because the dataset's snow column is almost always zero (only 31 of 52,551 hours have any snow recorded), so snow is effectively missing as a feature.
- **Holidays are poorly handled at 24 h.** Holiday-hour MAE is 611 at 24 h against 224 overall, and the remaining three of the ten worst errors are the 4 July 2018 morning, forecast like a normal weekday rush hour. There are only 35 holiday days in the training years, too few to learn each holiday's shape. At 1 h the error is much smaller (169) because recent volume already shows the holiday.
- **Rush hours and Mondays/Saturdays carry most of the error.** By hour, MAE peaks at 7 to 8 am and 4 to 5 pm (about 350) and is lowest overnight (about 30 to 70). By weekday, Monday and Saturday are worst (about 300); both storm Mondays and the Saturday blizzard drive this.
- **At 1 h the worst errors are sudden drops and late-night surges.** Sudden mid-day drops (21 May 2018 at 13:00, 17 January 2018 at 15:00) look like incidents or lane closures. A cluster of 22:00 to 23:00 under-forecasts (11, 12, 28 and 29 September, 1 July 2018), with about 3,000 vehicles against forecasts of 1,100 to 2,100, look like event traffic or night-time construction detours. I have not confirmed these causes; they are my reading of the pattern.
- **Rain is not a problem, and the intervals miss the extremes.** Rainy-hour MAE (203 at 24 h) is no worse than overall, so the rain feature works. But storm and holiday hours fall far outside the 80% interval, which is one reason coverage at 1 to 12 h is slightly under 0.80. Next steps: a real snow or weather-forecast feature and holiday-name features (both listed in guide step 2.6).

Sources for storm dates: weather.gov/mpx/22January2018WinterStorm, dnr.state.mn.us/climate/journal/180122_heavy_snow.html, weather.gov/mpx/5Mar2018grade, mprnews.org/story/2018/04/14/epic-april-snow-with-strong-winds-blizzard-warning-includes-twin-cities

## Part 2: SHAP (24 h model)

The same hour last week is by far the strongest driver of the 24 h forecast, followed by the hour of day (t_hour_cos), current volume and the weekday. The holiday flag is rare but strong: on holidays it lowers the forecast by roughly 250 to 1,400 vehicles, so the model has learned that holidays are quieter, just not by enough for days like 4 July. Weather (temp_c) barely matters, consistent with the error analysis.

## Part 7: drift monitoring (24 h model, test year 2018)

- PSI of traffic volume, training vs test: 0.0146, well below 0.1, so the volume distribution is stable and there is no sign of drift.
- 7 of 39 test weeks have an MAE above 1.5 times the validation MAE (214.7): the weeks ending 14 Jan, 28 Jan, 25 Feb, 11 Mar, 8 Apr, 15 Apr and 8 Jul 2018. The worst is the week of the 14 April blizzard (MAE 527, 2.45 times validation), followed by the weeks holding the 22 January storm, the 5 March storm and 4 July. Winter weeks run hotter overall; from May to September almost every week is below the validation MAE.
- Reading: the bad weeks are one-off events (storms and holidays from the error analysis), not a lasting change in traffic, so retraining would not fix them. Better weather and holiday features would.

## Part 6: forecast-driven signal timing (simulation)

`python scripts/signal_demo.py` (and `--scale 0.15`, `--scale 0.35`) on every usable test hour of 2018 (6,334 hours). Each hour gets three two-phase plans, all scored against that hour's actual demand: a fixed 60 s cycle with equal greens, a Webster plan built from the 1-hour forecast (adaptive), and a Webster plan built from the true demand (oracle, the best any forecaster could do).

| Scale | Fixed delay (s/veh) | Adaptive delay | Oracle delay | Oversaturated hours (fixed / adaptive) |
|---|---|---|---|---|
| 0.15 | 14.3 | 11.3 | 11.3 | 0% / 0% |
| 0.25 (default) | 38.9 | 29.9 | 29.5 | 17.7% / 1.9% |
| 0.35 | 74.9 | 79.3 | 78.9 | 45.7% / 31.6% |

At the default scale the forecast-driven plan cuts average delay by 9.0 s per vehicle (23%) against fixed timing and is within 0.4 s of the oracle, so forecast error costs almost nothing here. It also cuts the share of oversaturated hours from 17.7% to 1.9%. Savings are largest in the shoulders of the rush hours (6 am, 8 to 10 am, 3 pm, 5 to 6 pm) and overnight. At the 7 am and 4 pm peaks the adaptive plans show slightly higher delay than fixed, and at scale 0.35 they lose overall; in both cases most hours are oversaturated, where the delay formula is capped and understates the fixed plan's delay, so those numbers should not be quoted.

Checks: oracle is never worse than the forecast plan (PASS) and the forecast plan is close to the oracle (PASS).

Assumptions (from `src/signalmind/signal.py` and `scripts/signal_demo.py`): 25% of freeway volume reaches the junction (`--scale`); approach A gets 60% of it from 06:00 to 10:59, 40% from 15:00 to 19:59, otherwise 50%; the split is assumed known, only the total is forecast; saturation flow 1,800 vehicles per hour of green per approach; 4 s lost time per phase, two phases; cycle 40 to 120 s; minimum green 7 s; fixed plan 60 s with equal greens; two-term Webster delay, capped at degree of saturation 0.98. The sensor is on a freeway, not at a junction, so these are illustrative numbers for an invented junction, not real-world signal gains.
