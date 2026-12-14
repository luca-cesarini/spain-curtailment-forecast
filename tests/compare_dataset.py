"""Test B: compare a rebuilt hourly dataset with the original model input, column by column.

Usage: python tests/compare_dataset.py REBUILT.csv ORIGINAL.csv
"""
import sys

import numpy as np
import pandas as pd

new = pd.read_csv(sys.argv[1], parse_dates=["time"], index_col="time")
old = pd.read_csv(sys.argv[2], parse_dates=["time"], index_col="time")

print(f"rows: rebuilt {len(new)}, original {len(old)}; "
      f"only in rebuilt {len(new.index.difference(old.index))}, only in original {len(old.index.difference(new.index))}")
idx = new.index.intersection(old.index)
rows = []
for col in old.columns:
    if col not in new.columns:
        rows.append({"column": col, "status": "missing in rebuilt"})
        continue
    a, b = new.loc[idx, col].astype(float), old.loc[idx, col].astype(float)
    diff = (a - b).abs()
    bad = diff > 1e-6 * np.maximum(1, b.abs())
    rows.append({"column": col, "hours_differing": int(bad.sum()), "max_abs_diff": float(diff.max()),
                 "first_differing_hour": str(diff[bad].index[0]) if bad.any() else ""})
print(pd.DataFrame(rows).to_string(index=False))
