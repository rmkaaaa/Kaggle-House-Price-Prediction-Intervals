# 90% house price prediction intervals

[Kaggle](https://www.kaggle.com/competitions/prediction-interval-competition-ii-house-price)

## Method

Split 200,000 sales into 120,000 fitting, 40,000 calibration and 40,000 validation rows. Compare unconditional limits, dollar and log residuals, log quantile trees and conformalized quantiles. For each miss, the Winkler score adds 20 times the distance outside the interval to its width. Lower is better.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
