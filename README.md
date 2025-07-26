# 90% house price prediction intervals

[Kaggle](https://www.kaggle.com/competitions/prediction-interval-competition-ii-house-price)

## Method

Split 200,000 sales into 120,000 fitting, 40,000 calibration and 40,000 validation rows. Compare unconditional limits, dollar and log residuals, log quantile trees and conformalized quantiles. For each miss, the Winkler score adds 20 times the distance outside the interval to its width. Lower is better.

## Results

Calibration raised coverage from 88.23% to 90.03%. Mean width rose from $268,000 to $279,820 while the score fell from 374,385 to 373,458. The final fit pools training and validation and retains the calibration set. Random sale splits may share properties or market conditions. These results measure interpolation, with no guarantee under future market shifts.

[Full comparison](scores.csv)

Калибровка приблизила покрытие к цели 90%. Плата за это — увеличение средней ширины на 11,8 тыс. долларов.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
