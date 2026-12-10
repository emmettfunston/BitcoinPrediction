# Predicting 15 minute Bitcoin direction

Can machine learning classifiers predict whether the next 15 minute BTC candle closes up or down?
Are their confidence values trustworthy, and does sizing trades by confidence help?

## Layout

| Notebook | What it does |
|---|---|
| `01_market_data.ipynb` | Downloads one year of Coinbase BTC-USD 15 minute candles, audits them, saves `data/candles.parquet` |
| `02_features_and_labels.ipynb` | Builds 10 trailing features, the next candle label, and the chronological folds |
| `03_models_and_calibration.ipynb` | Baselines, logistic regression, linear SVM and decision tree, tuned on the development folds, then calibration and the prediction ledger |
| `04_trading_and_results.ipynb` | Long or cash simulation with costs, comparing fixed size with confidence size |
| `05_extended_features_and_models.ipynb` | 23 more features, random forest and gradient boosting, selective trading thresholds, and a new untouched test on November 2026 |
| `06_horizons_and_history.ipynb` | Two more years of data, 1 hour and 4 hour horizons, monthly walk forward retraining, and a 13 month test |

Outputs: `data/prediction_ledger.parquet` (one row per model per prediction), tables in `results/`,
figures in `results/figures/`.

## Running

```bash
pip install -r requirements.txt
jupyter lab
```

Run the notebooks in order. Notebook 01 reuses `data/raw/coinbase_BTC-USD_15m_raw.csv` if it exists,
so results are reproducible. Delete that file only if you want to download the data again.

## Design decisions

* **Data:** Coinbase BTC-USD, 2025-11-01 to 2026-10-31 UTC, 35,015 candles. There is one gap of 25
  candles on 2026-05-08, and no example's feature window or target crosses it.
* **Prediction:** after candle *t* completes, predict whether candle *t+1* closes above its open.
  The entry price is the open of *t+1*, and the outcome is its close.
* **Leakage controls:** splits are by timestamp only. Expanding window development folds evaluate on
  months 5 and 6, 7 and 8, and 9 and 10. Months 11 and 12 are the final test. Training rows need a
  known outcome before the evaluation window starts, plus a one candle purge. Scalers are fitted
  inside each training window. The SVM's probability calibrator is always fitted on scores from an
  earlier period.
* **Frozen before the test:** hyperparameters (`results/frozen_choices.json`) and trading rules
  (`results/frozen_trading_rules.json`).

## Results from this run

**Direction.** On the development folds all three models reached about 52.2 to 52.4% balanced
accuracy (pooled n = 17,622, standard error 0.4 points), above both baselines in every fold. On the
untouched test months this fell to 50.8 to 51.2% (n = 5,856, standard error 0.65 points), which is
within about two standard errors of a coin flip. "Previous candle repeats" scored *below* 50% in
every window, so the weak signal the models found is short term mean reversion.

**Confidence.** In development, probabilities were reasonably calibrated and accuracy rose with
confidence, from about 51% in the lowest bin to 56 to 58% in the highest. On the test months the
Brier scores were no better than a constant 50% forecast, and the highest confidence bin (93 to 119
predictions for the linear models) was not more accurate than the rest.

**Trading.** Before costs, confidence sizing beat fixed sizing for logistic regression and the SVM
in both periods, and lost for the tree in both. But the gross edge is under 1 basis point per dollar
traded, so every strategy loses money at every positive cost level tested (2, 5 and 10 bps per
side). In most cases confidence sizing loses more, because it trades more.

## Extended experiments (notebook 05)

Months 11 and 12 had already been used as the test, so notebook 05 turns them into a fourth
development fold and uses **November 2026** as a new final test that nothing was tuned on.

* **Features:** 23 new features for velocity and acceleration, candle structure (wicks and where the
  close sits in the range), volume pressure, support and resistance (distance to the daily and weekly
  high and low, and to the nearest $1,000 level), and time of day. A truncation test confirms none of
  them use future candles.
* **Models:** logistic regression, random forest and gradient boosted trees, each with the original
  10 features and with all 33. No deep learning.
* **Direction:** the extended features added only 0.1 to 0.2 points in development, and the tree
  ensembles did no better than logistic regression. In November, five of six models scored 52.4 to
  52.6% balanced accuracy, above the noise band around 50%, so the small signal held up on new data.
* **Most useful new features:** where the close sits in the candle's range, the weekend flag and time
  of day. Support and resistance and acceleration added almost nothing.
* **Trading:** even buying only above 60% confidence and selling with a gap below it, no rule made
  money in development at 5 bps per side, so every frozen rule was to stay in cash. The best rules
  roughly broke even at 2 bps. A longer prediction horizon (1 or 4 hours) is the most promising next step.

## Longer horizons and more history (notebook 06)

Notebook 06 adds two more years of candles (from November 2023) and predicts the price 15 minutes,
1 hour and 4 hours ahead. Models are retrained every month on all earlier data. Every setting and
trading threshold is chosen on November 2024 to October 2025, then tested once on November 2025 to
November 2026 (13 months).

* **4 hours, gradient boosting:** the strongest result. 53.9% balanced accuracy over the test year
  (about 3.7 standard errors above 50%), and +5.8% before costs while holding BTC only 23% of the time
  in a year when buy and hold lost 46%. With 518 trades, costs of 5 bps per side turned this into −18%.
* **1 hour:** best in development (53.5%) but fell to 51 to 52% in the test year.
* **15 minutes:** above 50% in every one of the 25 walk forward months (52.6% over the test year), but
  worth well under 1 bp per trade, so it cannot pay for realistic costs.
* **Timing check:** some development profits came simply from being in the market during a rising
  year. Comparing held periods with cash periods removes that effect, and only the 4 hour gradient
  boosting model kept a positive difference in the test year, which was not statistically clear.

## Caveats

* One asset and one exchange. Test windows are two months (notebook 03), one month (notebook 05) and
  13 months (notebook 06).
* The notebook 06 test year overlaps the period studied in notebooks 01 to 05, so it is not perfectly
  blind, although no setting or threshold was tuned on it.
* The test period has been looked at once. Changing features, models or trading rules after seeing
  it and reporting the same test numbers again would no longer be a clean out of sample result.
* Fills at the candle open are an approximation. Real slippage and fees for a retail account are
  likely at or above the highest cost level used here.
