# Reproduction checks

Two checks compare this clean version with the original course notebook (December 2025, Windows, Python 3.13, XGBoost 3.1.1).

## Test A: models on the original dataset

The original merged dataset (`spain_full_dataset_with_curtailment_2023_2025.csv`, not in the repository because it contains OMIE, MIBGAS and EEX prices) was run through the clean modelling code:

```bash
python run_pipeline.py --input data/reference/original_model_input.csv --tag check --no-figures
python tests/compare_results.py check
```

Result on Linux: **50 of 84** numbers in the course presentation (`original_results.csv`) reproduced exactly.

- Exact: every decision tree, KNN and random forest forecast (MAE and RMSE, 1 h and 3 h, solar, wind and load), and the 1 h curtailment decision tree including its confusion matrix (TN 1685, FP 52, FN 3, TP 51).
- Not exact: all XGBoost results, plus the curtailment classifiers and scenarios, which take XGBoost forecasts as inputs. XGBoost row and column subsampling gives different results on Windows and Linux with the same seed. Examples: solar 1 h MAE 405.5 (course) vs 421.3 (Linux), load 1 h 412.6 vs 405.4, curtailment 1 h XGBoost F1 0.451 vs 0.429, ROC-AUC 0.995 for both.
- The 3 h random forest had no seed in the course version (course F1 0.169); with seed 42 it gives 0.281 on the original data.

To confirm the remaining numbers, run the two commands above on Windows with `requirements.txt` installed. They should then match apart from the 3 h random forest.

The original notebook recomputed lags and targets several times on frames that were already trimmed, so the three model blocks used slightly different sample windows. `config.py` keeps these windows (`WINDOW_GENERATION`, `WINDOW_LOAD`, `WINDOW_CURTAILMENT`); without them, even the deterministic models would not match.

## Test B: dataset rebuilt from raw files

```bash
python run_pipeline.py --no-figures
python tests/compare_dataset.py data/processed/spain_hourly_2023_2025.csv data/reference/original_model_input.csv
```

All 19,345 hours and 29 base columns match the original dataset except:

| Difference | Hours | Cause |
|---|---|---|
| `co2_price` | 1,017 | The original hourly CO2 file was edited in Excel; from the March 2023 clock change its timestamps ran one hour late until the October change. The daily price therefore changed one hour late on about 500 days. The clean version changes it at UTC midnight. |
| All columns at 2024-03-31 23:00 | 1 | On the spring DST day OMIE publishes 23 contracts. The original intermediate Excel file had a value for 23:00 (mean price 5.20) that is not in any raw file. The clean version interpolates this hour, as the original already did for the same day in 2023. |
| Float rounding | - | Differences below 3e-5 from CSV round-trips. |

Effect on results: forecast errors change by at most 1.5%; curtailment F1 scores change by up to 0.085 (one or two caught hours out of 54).
