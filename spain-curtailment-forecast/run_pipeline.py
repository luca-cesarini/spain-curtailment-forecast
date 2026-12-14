"""Run the full project: data -> features -> forecasts -> curtailment -> scenarios -> figures.

Usage
    python run_pipeline.py                     # build the dataset from raw data, then model
    python run_pipeline.py --from-processed    # skip the build, use data/processed/
    python run_pipeline.py --input FILE.csv    # model an existing hourly dataset
    python run_pipeline.py --fix-local-time --storage entsoe_net --tag variant
"""
import argparse

import pandas as pd

from src import config as C


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from-processed", action="store_true", help="use data/processed/ instead of rebuilding it")
    p.add_argument("--input", help="hourly dataset to model (skips the build)")
    p.add_argument("--fix-local-time", action="store_true", help="convert CET/CEST sources to UTC")
    p.add_argument("--fix-holidays", action="store_true", help="flag Spanish national holidays")
    p.add_argument("--storage", choices=["balance_file", "entsoe_net"], default=C.STORAGE_SOURCE)
    p.add_argument("--tag", default="main", help="suffix for result files")
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args()

    C.FIX_LOCAL_TIME = a.fix_local_time
    C.FIX_HOLIDAYS = a.fix_holidays
    C.STORAGE_SOURCE = a.storage

    # Imports after the settings are set, so every module sees the same values.
    from src import build_dataset, curtailment, features, figures, forecast, scenarios

    if a.input:
        df = pd.read_csv(a.input, parse_dates=["time"], index_col="time")
    elif a.from_processed:
        df = pd.read_csv(C.PROCESSED_FILE, parse_dates=["time"], index_col="time")
    else:
        print("[1/5] Building the hourly dataset")
        df = build_dataset.build()
        out = C.PROCESSED_FILE if a.tag == "main" else C.INTERIM / f"spain_hourly_{a.tag}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out)
        print(f"      saved {out.relative_to(C.ROOT)}  ({len(df)} hours, {df.shape[1]} columns)")

    print("[2/5] Features")
    df = features.add_lags_and_targets(features.add_curtailment_variables(df))

    print("[3/5] Solar, wind and load forecasts")
    fc_metrics, fc = forecast.run(df)

    print("[4/5] Curtailment classifiers")
    curt_metrics, probs, fitted = curtailment.run(df, fc)

    print("[5/5] Scenarios")
    sc_table, sc_curves = scenarios.run(fitted)

    C.METRICS.mkdir(parents=True, exist_ok=True)
    sfx = "" if a.tag == "main" else f"_{a.tag}"
    fc_metrics.to_csv(C.METRICS / f"forecast_metrics{sfx}.csv", index=False, float_format="%.4f")
    curt_metrics.to_csv(C.METRICS / f"curtailment_metrics{sfx}.csv", index=False, float_format="%.4f")
    sc_table.to_csv(C.METRICS / f"scenario_results{sfx}.csv", index=False, float_format="%.6f")

    if not a.no_figures:
        figures.make_all(df, fc, probs, sc_curves, suffix=sfx)
    print("Done. Results in results/")


if __name__ == "__main__":
    main()
