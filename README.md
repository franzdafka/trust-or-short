# Trust or Short? — predicting the sign of next-day asset-allocation returns

My solution to the *Trust or Short? Predicting the Performance of Daily Asset Allocations* data challenge.
Each row is one (date, allocation) pair, i.e. a systematic long/short portfolio, with its last 20 daily returns, 20 days of signed volume, median turnover and an anonymised group.
The task is to predict whether the allocation's **next-day return is positive**; the metric is accuracy.

**Result:** 51.33% public accuracy, against 50.79% for the organisers' LightGBM benchmark. Cross-validated accuracy is 52.50%, against 52.12% for a replica of the benchmark.

## Data at a glance

- 527k training rows across 2,522 dates and 278 allocations; 31.9k test rows across 120 **unseen** dates. Every allocation appears in both sets.
- Dates are anonymised and shuffled, so the true time order is unknown.
- Classes are almost balanced: 50.7% of training targets are positive.
- Returns move together strongly. The date mean explains 7% of target variance and the date × group mean 17%.
  If you knew the sign of the date × group mean, you would get **61%** accuracy. That common daily direction is where most of the upside lies.

## Approach

**Features** (`src/feats.py`, `src/feats2.py`)
- **Own history:** returns scaled by the allocation's 20-day volatility; momentum z-scores over 1/2/3/5/10/20 days; share of up-days; skew; drawdown; lag-1 autocorrelation; signed-volume aggregates.
- **Cross-section:** for each date and each date × group, the mean of key features, each allocation's deviation from that mean, and its rank within the day.
- **Residual momentum:** using every allocation in a date, I rebuild 20-day *market* and *group* return series (leave-one-out, i.e. excluding the allocation itself). Each allocation then gets its beta, correlation and idiosyncratic volatility against those series, plus momentum z-scores and autocorrelation of its residual returns. The market and group series also get z-scores of their own.
- **Return × volume:** correlation between returns and signed volume, and the return on high-volume days minus the return on low-volume days.
- **Allocation target encoding:** a smoothed historical hit-rate for each allocation, always computed out-of-fold.

**Models** (`src/final2.py`)
Two LightGBM models, each averaged over 3 seeds and then blended with their predictions divided by their standard deviation:
1. A regressor on the target divided by 20-day volatility, clipped to ±5.
2. A binary classifier on the sign of the target.

Both use heavy regularisation: `num_leaves=15, min_data_in_leaf=500, feature_fraction=0.7, bagging=0.7, lambda_l2=10`, with 600 rounds at a learning rate of 0.02.

## Validation

- **Folds:** 5-fold KFold over *dates*, so a date's rows never appear in both train and validation (`src/cv.py`).
- **Target encoding:** for each training fold it is computed through an inner out-of-fold loop, so no row ever sees its own label.
- **Significance:** confidence intervals come from a **date-level bootstrap** with 5,000 resamples (`src/boot.py`).
  Accuracy on a single day has a standard deviation of about 8.7 points, so with 120 test dates the public score carries ±0.7 points of noise on its own.

## Results

| Model | CV acc | 95% CI | Δ vs benchmark (95% CI) | Public LB |
|---|---|---|---|---|
| Benchmark replica (organisers' LightGBM) | 52.12 | [51.81, 52.42] | — | 50.79 (official) |
| v1, no allocation target encoding | 52.17 | [51.86, 52.48] | +0.05 [−0.17, +0.27] | — |
| v1: vol-normalised + cross-sectional features | 52.30 | [51.98, 52.61] | +0.17 [−0.05, +0.39] | **51.33** |
| v2: v1 + residual momentum + market/group history + return×volume | **52.50** | [52.18, 52.81] | **+0.38 [+0.14, +0.62]** | 51.24 |

- **v2 against v1 on CV:** +0.21 points, 95% CI [+0.07, +0.34].
- **v1 against v2 on the public leaderboard:** v1 is 0.09 points higher. The two models agree on 91% of rows, so that gap is well within noise. The final model was chosen by CV, not by the public score.

## Findings

- **Yesterday's return is the strongest single signal.** It has a correlation of 0.085 with the target and gets the sign right 51.9% of the time on its own. Part of this is momentum of the market and group, not of the allocation itself, which is why separating the residual from the common component helps.
- **Volume features carry almost no standalone signal** (|corr| < 0.005).
- **Allocations have persistent biases.** Out-of-fold, their historical hit-rates alone reach 51.2%, and removing the target encoding costs about 0.13 points of CV accuracy.
- **CV is about 1–1.4 points optimistic for every model, the benchmark included.**
  If test sets were random 120-date subsets, the benchmark would score as low as 50.79% only about 3% of the time.
  So either neighbouring dates leak through their overlapping 20-day windows, or the test period is a different market regime. Because the gap is the same for all models, it is a property of the validation scheme, not of any one feature set.

## Next steps

- Reconstruct the date order by matching overlapping return windows: `RET_2..20` on day *t+1* against `RET_1..19` on day *t*. That would allow a proper walk-forward validation.
- Check whether the allocation target encoding still helps on the latest dates.
- Add a linear model on rank-gauss features to the blend to diversify its errors.

## Reproduce

Put `X_train.csv`, `y_train.csv`, `X_test.csv` and `sample_submission.csv` in `data/`. The data is not included, per the challenge terms. Then run:

```bash
pip install -r requirements.txt
cd src
python load.py ../data/      # cache CSVs as parquet
python feats.py              # v1 features
python feats2.py             # v2 features
python cv2.py bench new_norm new_bin   # date-grouped CV, saves out-of-fold predictions
python boot.py bench new_norm+new_bin  # bootstrap CIs
python final2.py 0           # train on all data -> submission_v2.csv
```

The full CV takes about 25 minutes on 2 CPU cores.
