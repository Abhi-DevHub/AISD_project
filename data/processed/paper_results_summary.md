# TFT Paper Results

## Overall Metrics
- Model: tft
- Split date: 2025-01-01
- MAE: 34.8887
- RMSE: 53.0167
- Train rows: 70176
- Test rows: 35040
- Regions evaluated: 4

## Region Metrics

|      MAE |     RMSE | region   |   eval_points |
|---------:|---------:|:---------|--------------:|
| 15.2807  | 19.828   | AU       |            24 |
| 89.9341  | 97.5713  | DE       |            24 |
| 32.8894  | 36.4306  | GB       |            24 |
|  1.45046 |  1.60102 | SE       |            24 |

## Produced Artifacts
- data/processed/merged_data.csv
- data/processed/forecast.csv
- data/processed/forecast_multi_region.csv
- data/processed/forecast_metrics.json
- data/processed/tft_region_metrics.csv