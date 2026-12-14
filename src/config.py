"""Project settings: paths, dates, model parameters and analysis variants.

All other modules read their settings from here. Nothing else contains a file path.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"
METRICS = RESULTS / "metrics"
FIGURES = RESULTS / "figures"

# Raw inputs (see README, "Data")
ENTSOE = RAW / "entsoe"
ERA5 = RAW / "era5"
OMIE = RAW / "omie"
MIBGAS_FILE = RAW / "mibgas" / "gas_2023_2025.csv"
EEX_FILE = RAW / "eex" / "carbonprice_2023_2025.xlsx"
STORAGE_BALANCE_FILE = RAW / "storage" / "storageflow_2023_2025.xlsx"

PROCESSED_FILE = PROCESSED / "spain_hourly_2023_2025.csv"

# Study period (UTC). The sample ends on the last day covered by all sources.
START = "2023-01-01 00:00"
END = "2025-03-17 00:00"
TEST_YEAR = 2025  # train: 2023-2024, test: 1 Jan - 16 Mar 2025

SEED = 42

# ---------------------------------------------------------------------------
# Analysis variants. The defaults reproduce the course project.
# ---------------------------------------------------------------------------
# ENTSO-E cross-border flows and capacities and OMIE prices are published in
# Spanish local time (CET/CEST). The original project read them as UTC, which
# shifts them by 1 h (winter) or 2 h (summer) against the other series.
#   False: original alignment (reproduces the project results)
#   True:  convert local time to UTC
FIX_LOCAL_TIME = False

# Holiday flag. The original code never flagged a holiday (is_holiday = 0
# in every hour). False keeps that; True flags Spanish national holidays.
FIX_HOLIDAYS = False

# Storage feature.
#   "balance_file": daily storage balance from storageflow_2023_2025.xlsx,
#                   spread evenly over 24 h (original; source of the file unclear)
#   "entsoe_net":   ENTSO-E hydro pumped storage, generation minus pumping (MW)
STORAGE_SOURCE = "balance_file"

# ---------------------------------------------------------------------------
# Sample windows of the original run.
# The original notebook recomputed lags and targets several times on frames
# that had already been trimmed, so each model block used a slightly different
# window. Keeping these windows reproduces the reported numbers exactly.
# ---------------------------------------------------------------------------
WINDOW_GENERATION = ("2023-01-05 00:00", "2025-03-16 21:00")
WINDOW_LOAD = ("2023-01-06 00:00", "2025-03-16 18:00")
WINDOW_CURTAILMENT = ("2023-01-07 00:00", "2025-03-16 14:00")

# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
WEATHER_VARS = ["t2m", "RH", "tcc", "ghi", "wind100_mean", "wind100_std", "wind_dir_mean"]
WEATHER_LAGS = [1, 2, 3]
GEN_LAGS = [1, 2, 3, 6, 12, 24]
ROLL_WINDOWS = [3, 6, 12, 24]
CURT_LAGS = [1, 2, 3, 24]
HORIZONS = {"1h": 1, "3h": 3}

# Curtailment proxy: hour with a negative OMIE intraday mean price
EXPORT_BLOCKED_THRESHOLD = 0.95  # interconnector utilisation above this = saturated

# ---------------------------------------------------------------------------
# Model parameters (unchanged from the course project)
# ---------------------------------------------------------------------------
REGRESSORS = {
    "Decision Tree": ("DecisionTreeRegressor", dict(max_depth=4)),
    "KNN": ("KNeighborsRegressor", dict(n_neighbors=5)),
    "Random Forest": ("RandomForestRegressor", dict(n_estimators=300, max_depth=12, n_jobs=-1, random_state=SEED)),
    "XGBoost": ("XGBRegressor", dict(n_estimators=300, max_depth=8, learning_rate=0.05, subsample=0.9,
                                     colsample_bytree=0.9, tree_method="hist", random_state=SEED)),
}

CLASSIFIERS = {
    "1h": {
        "Decision Tree": ("DecisionTreeClassifier", dict(max_depth=4, class_weight="balanced", random_state=SEED)),
        "KNN": ("KNeighborsClassifier", dict(n_neighbors=5)),
        "Random Forest": ("RandomForestClassifier", dict(n_estimators=300, max_depth=12, n_jobs=-1,
                                                         class_weight="balanced", random_state=SEED)),
        "XGBoost": ("XGBClassifier", dict(n_estimators=400, max_depth=7, learning_rate=0.05, subsample=0.9,
                                          colsample_bytree=0.9, objective="binary:logistic",
                                          eval_metric="logloss", random_state=SEED)),
    },
    "3h": {
        # The original 3h models had no seeds. XGBoost then uses its fixed
        # default (0), so it is kept as is. The random forest was not
        # reproducible without a seed; the clean version fixes it at SEED.
        "Decision Tree": ("DecisionTreeClassifier", dict(max_depth=4)),
        "KNN": ("KNeighborsClassifier", dict(n_neighbors=5)),
        "Random Forest": ("RandomForestClassifier", dict(n_estimators=200, random_state=SEED)),
        "XGBoost": ("XGBClassifier", dict(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8,
                                          colsample_bytree=0.8, objective="binary:logistic",
                                          eval_metric="logloss")),
    },
}

# Scenario shocks, applied to the 1h curtailment model's test inputs
SCENARIOS = {
    "Base": {},
    "PV +20%": {"Solar": 1.20},
    "Wind +20%": {"Wind_onshore": 1.20},
    "Load +10%": {"load_MW": 1.10},
    "Interconnection -30%": {"intratio_FR": 0.70, "intratio_PT": 0.70},
    "Worst case": {"Solar": 1.30, "Wind_onshore": 1.30, "load_MW": 0.90},
}
RISK_THRESHOLD = 0.5
