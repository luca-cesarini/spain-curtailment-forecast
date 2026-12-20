# Curtailment risk in the Spanish renewable energy transition: a forecasting model

> **Status (December 2026):** this is version 1, the cleaned course project. A review found
> data-handling issues (time zones, date parsing, inputs that use information not yet published
> at forecast time) and showed that a simple persistence baseline matches or beats the classifiers
> one hour ahead. Version 2, now in progress, corrects these and reports results against that baseline.

Individual project for *Machine Learning for Energy Markets Data Analysis* (KAIST Graduate School of Green Growth and Sustainability, autumn 2025). This repository is a cleaned version of the original course code: same data, same method and same models, rewritten as a pipeline that runs end to end with one command.

## Question

Can hourly curtailment risk in Spain be forecast 1 and 3 hours ahead from renewable generation, demand, weather, prices and cross-border grid conditions? And how does the predicted risk respond to more solar, more wind, higher demand or less interconnection?

## Data

Hourly, 1 January 2023 to 17 March 2025 (19,345 hours), all in UTC.

| Source | Variables |
|---|---|
| ENTSO-E Transparency Platform | Solar and onshore wind generation, total load, ES-FR and ES-PT physical flows, interconnector capacity, pumped storage |
| Copernicus ERA5 reanalysis | Spain-average temperature, humidity (from dewpoint), cloud cover, solar irradiance, 100 m wind speed and direction |
| OMIE | Intraday minimum, maximum, mean and marginal prices |
| MIBGAS | Day-ahead gas price (PVB) |
| EEX | EU ETS primary auction price |

ENTSO-E data and the processed ERA5 series are included. OMIE, MIBGAS and EEX data are not redistributed; [data/README.md](data/README.md) explains how to download them.

**The target is a proxy.** There is no public hourly curtailment series in this dataset, so an hour counts as a "curtailment hour" when the OMIE intraday mean price is negative. That's 1,023 of 19,345 hours (5.3%), and 54 of the 1,791 test hours. Negative prices and curtailment go together in Spain, but they aren't the same thing.

## Method

```
raw data ─► hourly UTC dataset ─► features ─► solar / wind / load forecasts ─► curtailment classifiers ─► scenarios
```

1. **Dataset** (`src/sources.py`, `src/build_dataset.py`): one loader per source, merged on the hourly UTC index. Gaps (two DST hours) are filled by time interpolation.
2. **Features** (`src/features.py`): lags (1-24 h) and rolling means (3-24 h) of generation and load, weather lags (1-3 h), calendar variables, interconnector utilisation, renewable surplus (solar + wind − load) and lagged curtailment flags.
3. **Generation and load forecasts** (`src/forecast.py`): decision tree, k-nearest neighbours, random forest and XGBoost, 1 h and 3 h ahead. Train 2023-2024, test 1 January - 16 March 2025.
4. **Curtailment classifiers** (`src/curtailment.py`): the same four model types predict the proxy flag 1 h and 3 h ahead. Training uses observed solar, wind and load; in the test period these three inputs are replaced by the XGBoost forecasts for the same horizon, so the classifier never sees actual future generation or demand.
5. **Scenarios** (`src/scenarios.py`): the trained 1 h XGBoost classifier is rerun with shocked test inputs (PV +20%, wind +20%, load +10%, interconnector utilisation −30%, and a combined case). There's no retraining.

## Results

Numbers below come from `python run_pipeline.py` (dataset rebuilt from raw files, Linux). Full tables are in `results/metrics/`.

**Forecasts.** XGBoost has the lowest error for every target and horizon, although for 1 h wind the random forest is only 4 MW behind. In the course run on Windows, the random forest came out slightly ahead for 1 h wind (see below on platform differences).

| MAE (MW), XGBoost | 1 h ahead | 3 h ahead |
|---|---|---|
| Solar | 415 | 735 |
| Wind onshore | 393 | 941 |
| Load | 406 | 671 |

**Curtailment risk.** Ranking works well at 1 h and reasonably at 3 h, but turning probabilities into yes/no calls at the default 0.5 threshold misses many events.

| Test period: 54 curtailment hours of 1,791 | ROC-AUC | F1 | Hours caught | False alarms |
|---|---|---|---|---|
| 1 h, XGBoost | 0.995 | 0.51 | 19 | 1 |
| 1 h, decision tree | 0.974 | 0.65 | 51 | 52 |
| 3 h, XGBoost | 0.978 | 0.04 | 1 | 1 |
| 3 h, decision tree | 0.915 | 0.53 | 24 | 12 |

![Predicted 1 h curtailment probability against negative-price hours, January to March 2025](results/figures/curtailment_risk_1h.png)

The XGBoost probability spikes in the hours before nearly every negative-price episode in the test period, with one clear false alarm on 12 January. It is cautious, though: at the 0.5 cut-off it flags only the most obvious hours, while the shallow decision tree flags almost every event at the cost of 52 false alarms.

**Scenarios.** The mean predicted probability stays between 1.13% and 1.24% in every scenario (base 1.22%). That spread is smaller than the effect of the data-handling choices below, so I don't read anything into the ranking of scenarios. The likely reason is that the classifier leans on current prices and lagged curtailment flags, which the shocks leave unchanged.

### Robustness to data handling

Three data steps from the course version are questionable. Each one can be switched on its own (see `python run_pipeline.py --help`):

| XGBoost | Original handling | Local time → UTC | ENTSO-E storage | Holidays flagged |
|---|---|---|---|---|
| Solar 1 h MAE | 415 | 418 | 415 | 415 |
| Load 1 h MAE | 406 | 400 | 406 | 406 |
| Curtailment 1 h F1 / AUC | 0.51 / 0.995 | 0.44 / 0.994 | 0.49 / 0.995 | 0.41 / 0.995 |
| Curtailment 3 h F1 / AUC | 0.04 / 0.978 | 0.07 / 0.977 | 0.00 / 0.979 | 0.00 / 0.978 |

- **Local time.** ENTSO-E flows and capacities and OMIE prices are published in Spanish local time; the course version read them as UTC, shifting them 1-2 hours against everything else. Converting them properly raises the correlation between solar output and the intraday price from −0.26 to −0.32, which suggests the corrected alignment is the right one.
- **Storage.** The original storage feature comes from a daily balance file whose construction I can no longer trace (it matches ENTSO-E pumped storage with R² = 0.91). The alternative uses ENTSO-E pumped-storage generation minus pumping.
- **Holidays.** In the course code, the holiday check compared time-zone-aware timestamps with plain dates, so no hour was ever flagged.

Forecast errors barely move. ROC-AUC holds at about 0.99 for 1 h. F1, however, swings between 0.41 and 0.51 for the same model because with 54 events, one more or one fewer caught hour moves F1 by about 0.02. Treat the F1 values as rough.

### Reproducing the course results

The clean code reproduces the course results exactly where the platform allows it: run on the original course dataset, 50 of the 84 numbers reported in the course presentation match to the last decimal (every decision tree, KNN and random forest forecast, and the full confusion matrix of the 1 h decision tree). The other 34 all involve XGBoost or models fed by XGBoost forecasts. The course notebook ran on Windows, and XGBoost's row and column subsampling gives different results on Windows and Linux even with the same seed. Details and the remaining small data differences are in [tests/REPRODUCTION.md](tests/REPRODUCTION.md).

## How to run

Python 3.13.

```bash
git clone https://github.com/luca-cesarini/spain-curtailment-forecast.git
cd spain-curtailment-forecast
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download the OMIE, MIBGAS and EEX files as described in [data/README.md](data/README.md), then:

```bash
python run_pipeline.py                                    # build data, train, evaluate (about 10 min)
python run_pipeline.py --from-processed                   # reuse data/processed/
python run_pipeline.py --fix-local-time --tag localtime   # a robustness variant
```

Results go to `results/metrics/` and `results/figures/`; `notebooks/results_overview.ipynb` shows them in one place. To rebuild the ERA5 weather series from raw downloads, run `python -m src.weather`.

## What I would improve

- **Measure curtailment, not negative prices.** Red Eléctrica publishes curtailment and technical-constraint redispatch volumes; these would make the target the thing the title promises.
- **Make the corrected data handling the default:** local time converted to UTC, holidays flagged, and the documented ENTSO-E storage series instead of the untraceable daily file.
- **Report every result against a persistence baseline** ("the next hour looks like this hour"). The version 2 review showed that persistence matches or beats the classifiers one hour ahead; version 2 will report all models against this baseline.
- **Fix two feature definitions.** `curtailment_pressure` contains `curtailment_intensity.replace(0, 1)`, which adds 1 in every hour with a non-negative price; the mean wind direction is an arithmetic mean of angles, where a circular mean is correct.
- **Rebuild the interconnection scenario.** "Interconnection −30%" scales the utilisation ratio, which models *less* congestion. A capacity cut should lower capacity and recompute utilisation.
- **Test on more than one winter.** The test period has 54 events, all between January and March. In 2023-2025, March to May held 53% of all negative-price hours (April alone 257). Rolling-origin evaluation over the whole period would test the models in those months, and a tuned decision threshold (from precision-recall curves) would deal with the class imbalance.
- **Use weather forecasts instead of reanalysis** for a forecasting setup that could actually run in real time.

## Repository structure

```
run_pipeline.py          one command for the whole project
src/
  config.py              paths, dates, sample windows, model parameters, variants
  sources.py             one loader per data source
  weather.py             ERA5 raw files -> Spain-average series
  build_dataset.py       merge and gap filling
  features.py            curtailment proxy, indicators, lags, targets
  models.py              model factory, split, metrics
  forecast.py            solar, wind, load forecasts
  curtailment.py         curtailment classifiers
  scenarios.py           scenario shocks
  figures.py             plots
notebooks/results_overview.ipynb
results/metrics/, results/figures/
tests/                   reproduction checks against the course results
data/                    see data/README.md
```

## Credits

The modelling follows the methods taught in the course, based on G. James, D. Witten, T. Hastie, R. Tibshirani and J. Taylor, *An Introduction to Statistical Learning with Applications in Python* (Springer, 2023). Parts of the original code were written with help from ChatGPT; the research question, choice of data, method and interpretation are my own.

Data: ENTSO-E Transparency Platform; OMIE; MIBGAS; EEX. Contains modified Copernicus Climate Change Service information (2025); neither the European Commission nor ECMWF is responsible for any use of the Copernicus information or data it contains.

Code: MIT licence (see [LICENSE](LICENSE)).
