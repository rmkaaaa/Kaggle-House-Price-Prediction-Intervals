# 90% house price prediction intervals

[Kaggle](https://www.kaggle.com/competitions/prediction-interval-competition-ii-house-price)

## Method

Split 200,000 sales into 120,000 fitting, 40,000 calibration and 40,000 validation rows. Compare unconditional limits, dollar and log residuals, log quantile trees and conformalized quantiles. For each miss, the Winkler score adds 20 times the distance outside the interval to its width. Lower is better.

## Results

Calibration raised coverage from 88.23% to 90.03%. Mean width rose from $268,000 to $279,820 while the score fell from 374,385 to 373,458. The final fit pools training and validation and retains the calibration set. Random sale splits may share properties or market conditions. These results measure interpolation, with no guarantee under future market shifts.

[Full comparison](scores.csv)

Калибровка приблизила покрытие к цели 90%. Плата за это — увеличение средней ширины на 11,8 тыс. долларов.

## Reproduce

Place dataset.csv, test.csv and sample_submission.csv under `data/`. From the repository root, use Python 3.12 in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
shasum -a 256 -c inputs.sha256
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python train.py
python -m unittest
```

The local submission.csv stays outside Git. No leaderboard submission is included.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
