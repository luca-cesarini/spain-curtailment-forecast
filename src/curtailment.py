"""Curtailment-risk classifiers, 1 h and 3 h ahead.

Models are trained on observed solar, wind and load (2023-2024). In the 2025
test set, these three inputs are replaced by the XGBoost forecasts for the same
horizon, so the classifier does not see actual future generation or demand.
"""
import pandas as pd

from . import config as C
from .features import curtailment_features
from .models import build, classification_metrics, split

FORECAST_INPUTS = ["Solar", "Wind_onshore", "load_MW"]


def test_inputs(test: pd.DataFrame, forecasts: dict, horizon: str) -> pd.DataFrame:
    """Swap actual solar, wind and load for their forecasts."""
    out = test.copy()
    for col in FORECAST_INPUTS:
        out[col] = forecasts[(col, horizon)]
    return out


def run(df: pd.DataFrame, forecasts: dict):
    """Returns a metrics table, test-set probabilities and the fitted 1h models."""
    features = curtailment_features()
    rows, probs, fitted = [], {}, {}
    for horizon, h in C.HORIZONS.items():
        target = f"curt_flag_t{h}"
        train, test = split(df.dropna(subset=features + [target]), C.WINDOW_CURTAILMENT)
        test = test_inputs(test, forecasts, horizon).dropna(subset=features)
        y_train, y_test = train[target].astype(int), test[target].astype(int)
        for name, spec in C.CLASSIFIERS[horizon].items():
            model = build(spec).fit(train[features], y_train)
            pred = model.predict(test[features])
            prob = model.predict_proba(test[features])[:, 1]
            m = classification_metrics(y_test, pred, prob)
            rows.append({"horizon": horizon, "model": name, **m})
            probs[(horizon, name)] = pd.Series(prob, index=test.index)
            fitted[(horizon, name)] = (model, test)
            print(f"  {horizon} {name:13s} acc={m['Accuracy']:.3f} F1={m['F1']:.3f} "
                  f"AUC={m['ROC_AUC']:.3f}  [TN {m['TN']} FP {m['FP']} FN {m['FN']} TP {m['TP']}]")
    return pd.DataFrame(rows), probs, fitted
