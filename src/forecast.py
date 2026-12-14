"""Solar, wind and load forecasts, 1 h and 3 h ahead."""
import pandas as pd

from . import config as C
from .features import forecast_features
from .models import build, regression_metrics, split

# (column, target prefix, sample window)
TARGETS = {
    "Solar": ("Solar", "Solar", C.WINDOW_GENERATION),
    "Wind": ("Wind_onshore", "Wind", C.WINDOW_GENERATION),
    "Load": ("load_MW", "load", C.WINDOW_LOAD),
}


def run(df: pd.DataFrame):
    """Fit every model for every target and horizon.

    Returns a metrics table and the XGBoost test-set forecasts, which feed the
    curtailment models.
    """
    rows, forecasts = [], {}
    for target, (col, prefix, window) in TARGETS.items():
        train, test = split(df, window)
        X_train, X_test = train[forecast_features(col)], test[forecast_features(col)]
        for horizon, h in C.HORIZONS.items():
            y_col = f"{prefix}_t{h}"
            for name, spec in C.REGRESSORS.items():
                model = build(spec).fit(X_train, train[y_col])
                pred = model.predict(X_test)
                rows.append({"target": target, "horizon": horizon, "model": name,
                             **regression_metrics(test[y_col], pred)})
                if name == "XGBoost":
                    forecasts[(col, horizon)] = pd.Series(pred, index=test.index)
                print(f"  {target:5s} {horizon} {name:13s} MAE={rows[-1]['MAE']:9.3f} RMSE={rows[-1]['RMSE']:9.3f}")
    return pd.DataFrame(rows), forecasts
