"""Test A: compare pipeline results with the numbers reported in the course project.

Usage: python tests/compare_results.py [TAG]   (TAG: suffix of the result files, default "main")
Prints every number that differs after rounding to the reported precision.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "results" / "metrics"
sfx = "" if len(sys.argv) < 2 or sys.argv[1] == "main" else f"_{sys.argv[1]}"

ref = pd.read_csv(ROOT / "tests" / "original_results.csv")
fc = pd.read_csv(M / f"forecast_metrics{sfx}.csv").melt(["target", "horizon", "model"], var_name="metric")
fc["block"] = "forecast"
cu = pd.read_csv(M / f"curtailment_metrics{sfx}.csv")
cu = cu[["horizon", "model", "Accuracy", "F1", "ROC_AUC"]].melt(["horizon", "model"], var_name="metric")
cu["block"], cu["target"] = "curtailment", "curt"
sc = pd.read_csv(M / f"scenario_results{sfx}.csv").melt("scenario", var_name="metric")
sc = sc.rename(columns={"scenario": "target"}).assign(block="scenario", horizon="1h", model="XGBoost")
new = pd.concat([fc, cu, sc])

m = ref.merge(new, on=["block", "target", "horizon", "model", "metric"], suffixes=("_reported", "_now"))
m["decimals"] = m["block"].map({"forecast": 3, "curtailment": 3, "scenario": 5})
m["value_now"] = m.apply(lambda r: round(r["value_now"], r["decimals"]), axis=1)
m["same"] = (m["value_now"] - m["value_reported"]).abs() < 1e-9
print(f"{m['same'].sum()} of {len(m)} reported numbers reproduced exactly")
diff = m[~m["same"]].drop(columns=["same", "decimals"])
if len(diff):
    print(diff.to_string(index=False))
