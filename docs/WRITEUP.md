# Forecasting I-94 traffic a day ahead: what worked, what didn't, and where it breaks

*SignalMind project report, December 2026*

## 1. The problem and why it matters

Traffic volume on a city freeway follows a strong rhythm: quiet nights, a sharp morning peak, a midday plateau, a second peak in the evening, and lighter weekends. If you can forecast that rhythm a few hours or a day ahead, you can plan staffing for incident response, time maintenance work for quiet hours, warn drivers about congestion, and, the main goal of this project, replace signals that run on a constant timing plan with plans that adapt to the traffic that is about to arrive.

SignalMind forecasts hourly traffic volume on westbound I-94 between Minneapolis and St Paul, 1, 3, 6, 12 and 24 hours ahead, and gives an 80% prediction interval with every forecast. The goal was not just a model with a good number, but a workflow you can trust: no information from the future, honest baselines, statistical comparisons, and a clear account of where the model fails.

## 2. Data and cleaning decisions

The data is the UCI Metro Interstate Traffic Volume dataset (Hogue, 2019, https://doi.org/10.24432/C5X60B): 48,204 hourly records from one MnDOT sensor, October 2012 to September 2018, with temperature, rain, snow, cloud cover and a holiday flag.

The raw table needed four decisions:

- **Duplicate hours.** 7,629 timestamps appear more than once, because the weather description is split across rows. These were averaged to one row per hour.
- **Missing hours.** On a complete hourly index there are 52,551 hours, so many are missing. Gaps of up to 3 hours in volume were filled by linear interpolation; longer gaps were left missing and those hours dropped, never invented. The biggest gap runs from August 2014 to June 2015 (7,386 hours), so 2014 and 2015 are thin.
- **Impossible sensor values.** Temperatures of 0 Kelvin and one extreme rain reading were treated as missing.
- **Holidays.** The holiday name only appears on the midnight row, so it was spread to the whole day.

## 3. A split that cannot leak

Every forecast is made at an origin time *t* and uses only what was known at *t*: recent volumes, lags such as the same hour yesterday and last week, rolling statistics, weather at *t*, and calendar facts about the target hour (which are known in advance). Samples are assigned to train, validation or test by their **target** time, so no training target ever falls inside the validation or test period:

| Split | Period | Samples (1 h) |
|---|---|---|
| Train | up to end of 2016 | 23,478 |
| Validation | 2017 | 8,645 |
| Test | January to September 2018 | 6,517 |

Two automated tests guard this: changing future volumes must not change any past feature, and no training target may reach the validation period. Both pass. Random splits were never used, because on a time series they quietly leak the future into training and produce results that look far better than they are.

All model choices were made on validation. The test set was used once, at the end.

## 4. Baselines first

A forecasting model is only worth something if it beats simple rules. Seven models were compared at 1 and 24 hours (validation MAE, vehicles per hour):

| Model | 1 h | 24 h |
|---|---|---|
| LightGBM | **149.8** | **221.4** |
| Hist gradient boosting | 152.4 | 222.2 |
| Random forest | 157.9 | 225.9 |
| Ridge regression | 220.1 | 316.3 |
| Historical average (weekday × hour) | 283.7 | 283.3 |
| Seasonal naive (same hour last week) | 302.2 | 299.1 |
| Persistence (same as now) | 596.0 | 549.4 |

The tree models clearly win, and LightGBM beats the best simple baseline, the historical average, by 47% at 1 hour and 22% at 24 hours.

The surprise was persistence. It is usually a strong baseline one hour ahead, but here it was the worst model at both horizons. On this freeway traffic rises or falls by about 600 vehicles from one hour to the next around the rush hours (I measured 597 on the validation year), so "the same as now" misses badly. The daily pattern matters much more than the current level.

## 5. What each improvement bought

Each change was tried on its own and logged against the 24-hour validation MAE:

| Step | Change | Validation MAE |
|---|---|---|
| 1 | LightGBM, basic features | 221.4 |
| 2 | Rich features (more lags, rolling means and standard deviations, 1-hour difference, 6-hour rain, sine/cosine of hour and weekday) | 224.1 |
| 3 | Rich features plus Optuna-tuned parameters | **214.7** |

Richer features alone made the 24-hour model slightly worse. Most of the new features describe the last few hours, which helps the next hour but adds noise to a forecast for tomorrow. Tuning (20 Optuna trials per horizon, cross-validated inside the training years only) more than recovered the loss. The overall gain, about 3%, is modest: the basic features already captured most of the signal.

The final models (one per horizon, refit on train plus validation) on the 2018 test period:

| Horizon | Test MAE | Test R² | Baseline test MAE | 80% coverage | Bootstrap verdict |
|---|---|---|---|---|---|
| 1 h | 138.3 | 0.987 | 271.0 | 0.72 | LightGBM better |
| 3 h | 183.8 | 0.975 | 271.0 | 0.71 | LightGBM better |
| 6 h | 199.3 | 0.969 | 271.1 | 0.69 | LightGBM better |
| 12 h | 214.3 | 0.962 | 271.9 | 0.74 | LightGBM better |
| 24 h | 223.9 | 0.958 | 272.4 | 0.80 | LightGBM better |

Error grows with the horizon, as it should. The bootstrap comparison resamples whole days (24-hour blocks, because errors within a day are correlated) and finds LightGBM better than the baseline at every horizon; at 24 hours the mean saving is 48.5 vehicles per hour (95% interval 31.9 to 61.1).

SHAP values on the 24-hour model confirm what the baselines suggested: the same hour last week is by far the strongest feature, followed by the hour of day, the current volume and the weekday. Weather barely registers.

## 6. Deep learning

Not done for this release. The code for an LSTM and a Transformer, a fair comparison against LightGBM and an optional graph model on the METR-LA sensor network is in the repository (`train_deep.py`, `compare_deep_vs_gbm.py`, `train_gnn.py`), but was not run before the deadline. On a single-sensor table like this one, gradient boosting usually holds its own, so this is the first extension to try.

## 7. Where the model fails

The ten worst 24-hour errors tell a clear story:

- **Snowstorms.** Seven of the ten fall on three storm days: 22 January, 5 March and the record 14 April 2018 blizzard. Traffic fell to 1,400 to 2,000 vehicles per hour while the model expected a normal 4,900 to 6,000. The model had no way to know: the dataset's snow field is almost always zero (31 snowy hours in six years).
- **Holidays.** The other three are the morning of 4 July 2018, forecast like an ordinary weekday rush. Holiday hours have an MAE of 611 at 24 hours, almost three times the overall 224. The model has learned that holidays are quieter, but with only 35 holiday days in training it cannot learn each holiday's shape.
- **Rush hours, Mondays and Saturdays** carry the most error, largely because the storm days fell on two Mondays and a Saturday.
- **At 1 hour**, the worst misses are sudden midday drops and unexpected late-evening surges, which look like incidents, events or detours (not confirmed).

The intervals cover 69% to 74% of actual values at 1 to 12 hours, short of the 80% target. Storm and holiday hours, far outside any normal range, are a big part of the gap.

A drift check over the test year finds no shift in the traffic distribution (population stability index 0.015, well below the 0.1 threshold). Seven of 39 test weeks have an error above 1.5 times the validation MAE, and all seven contain the storms or 4 July. The problems are one-off events, not a changing road, so retraining more often would not fix them.

## 8. From forecasts to dynamic signal timing

Most signals run a fixed plan: the same cycle and the same green split all day. The point of forecasting is to change that. Every hour, SignalMind takes the 1-hour forecast and builds a new plan with Webster's method: the cycle length grows with total demand, and green time is split in proportion to each approach's demand. That plan is compared with a fixed 60-second plan with equal greens, and with a plan built from the true demand, the best any forecaster could achieve. Every plan is scored against the actual traffic of that hour, using Webster's delay formula.

The sensor sits on a freeway, not at a junction, so the junction is invented: 25% of the freeway volume reaches it, split 60/40 between two approaches in the morning rush, 40/60 in the evening rush and evenly otherwise. Saturation flow is 1,800 vehicles per hour of green, with 4 seconds lost per phase, a cycle of 40 to 120 seconds and a minimum green of 7 seconds.

Over all 6,334 usable test hours of 2018:

| Plan | Average delay (s per vehicle) | Oversaturated hours |
|---|---|---|
| Fixed time | 38.9 | 17.7% |
| Adaptive, from the forecast | 29.9 | 1.9% |
| Best possible (true demand) | 29.5 | 1.8% |

The forecast-driven plan cuts average delay by 9 seconds per vehicle, 23%, and is within 0.4 seconds of the plan that knows the future. In other words, the forecast is accurate enough that almost all of the available benefit is captured. It also nearly eliminates oversaturated hours, where queues would build up under fixed timing. The biggest savings come in the shoulders of the rush hours, when a fixed plan gives the lighter approach far too much green.

Two cautions. With less traffic (scale 0.15) the saving is 3 seconds per vehicle (21%); with much more (0.35), most hours are oversaturated for every plan, the delay formula is capped, and the comparison is not meaningful. The same happens at the 7 am and 4 pm peaks, where the adaptive plan even looks slightly worse. And the whole result is a simulation on an invented junction: it shows the method works, not what a real junction would gain. A traffic simulator such as SUMO, and real junction counts, would be the next step.

The dashboard's Signal timing tab shows the same comparison for any chosen hour.

## 9. Serving the forecasts

The models are served by a FastAPI service (`/health`, `/metrics`, `/forecast`, `/predict`) and a Streamlit dashboard. For 5 June 2018 at noon, all five forecasts and all five actual values fell inside their 80% intervals. A clean re-run of the whole pipeline from raw data reproduces the results exactly.

## 10. Limitations

- One sensor, one direction: the model does not transfer to other roads.
- Historical replay only: it has never seen a live feed.
- Blind to snow, because the source data does not record it.
- Weak on holidays, with few examples to learn from.
- Intervals slightly too narrow at short horizons.
- The 2014 to 2015 data gap leaves those years thin.
- The signal-timing gains are simulated on an invented junction, not measured.
- Not a traffic control system.

## 11. Next steps

1. **Add real weather.** Join historical snowfall from a weather station near the sensor; this targets the largest errors directly. A weather-forecast feature at the target time would go further, clearly labelled as optimistic.
2. **Holiday detail.** Use the holiday name (Christmas, Thanksgiving, Independence Day) and the days around it, instead of a single flag.
3. **Calibrate the intervals** with conformal prediction on the validation year so coverage hits 80%.
4. **Run the deep learning comparison** and test whether an average of LSTM and LightGBM beats both.
5. **Test the signal plans in a traffic simulator** (such as SUMO) with real junction counts, and forecast each approach separately instead of assuming the split.
