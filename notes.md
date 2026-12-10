# SignalMind notes

## Part 1: baselines

LightGBM won on validation at both horizons, with a validation MAE of 149.8 vehicles per hour at 1 h and 221.4 at 24 h. It beat the best simple baseline, the historical average (283.7 at 1 h and 283.3 at 24 h), by 133.9 (47%) at 1 h and by 61.9 (22%) at 24 h. The surprise was that persistence was the weakest model at both horizons (MAE 596.0 at 1 h): traffic on I-94 rises and falls by hundreds of vehicles from one hour to the next around the rush hours, so "same as now" misses badly, which I confirmed by computing the mean absolute hour-to-hour change in the validation year directly (597).
