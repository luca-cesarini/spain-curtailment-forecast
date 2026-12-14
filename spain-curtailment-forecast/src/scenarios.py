"""Scenario analysis: shock the inputs of the trained 1h XGBoost curtailment model.

No retraining. Each scenario multiplies one or more test-set inputs by a factor
and records the predicted curtailment probability.

Note: "Interconnection -30%" scales the interconnector *utilisation ratio*, not
capacity. Lower utilisation means less congestion, so this scenario does not
represent a loss of interconnection capacity (see README).
"""
import pandas as pd

from . import config as C
from .features import curtailment_features


def run(fitted: dict):
    model, test = fitted[("1h", "XGBoost")]
    features = curtailment_features()
    rows, curves = [], {}
    for name, shocks in C.SCENARIOS.items():
        x = test.copy()
        for col, factor in shocks.items():
            x[col] = x[col] * factor
        prob = model.predict_proba(x[features])[:, 1]
        curves[name] = pd.Series(prob, index=test.index)
        rows.append({"scenario": name, "mean_probability": float(prob.mean()),
                     "share_hours_above_threshold": float((prob > C.RISK_THRESHOLD).mean())})
        print(f"  {name:22s} mean p={rows[-1]['mean_probability']:.5f}  "
              f"share > {C.RISK_THRESHOLD}={rows[-1]['share_hours_above_threshold']:.5f}")
    return pd.DataFrame(rows), pd.DataFrame(curves)
