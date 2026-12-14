"""Merge all sources into one hourly UTC dataset (2023-01-01 00:00 to 2025-03-17 00:00).

Steps, as in the course project:
1. Core table: load, humidity, degree hours, generation, weather, calendar (inner join).
2. Add storage, OMIE intraday prices, gas and CO2 prices.
3. Remove duplicate hours, restore missing hours and fill gaps by time interpolation.
4. Add flows and interconnector utilisation; interpolate their gaps.
"""
import pandas as pd

from . import config as C
from . import sources as S

INTERPOLATE = ["load_MW", "RH", "HDH", "CDH", "Solar", "Wind_onshore", "tcc", "ghi", "t2m",
               "storage_flow", "min_price", "max_price", "mean_price", "marg_price",
               "co2_price", "gas_price"]
FLOWS = ["flow_FR", "flow_PT", "intratio_FR", "intratio_PT"]
FORWARD_FILL = ["wind100_mean", "wind100_std", "wind100_max", "wind_dir_mean"]

COLUMNS = ["load_MW", "RH", "HDH", "CDH", "Solar", "Wind_onshore", "tcc", "ghi", "t2m",
           "wind100_mean", "wind100_std", "wind100_max", "wind_dir_mean",
           "hour", "day_of_week", "month", "is_weekend", "is_holiday", "storage_flow",
           "min_price", "max_price", "mean_price", "marg_price", "co2_price", "gas_price",
           "flow_FR", "flow_PT", "intratio_FR", "intratio_PT"]


def core_table() -> pd.DataFrame:
    gen = S.generation().join(S.weather(), how="inner")
    load = S.load().to_frame()
    load["RH"] = S.relative_humidity(gen["t2m"], S.dewpoint())
    load["HDH"] = (18 - gen["t2m"]).clip(lower=0)
    load["CDH"] = (gen["t2m"] - 18).clip(lower=0)
    df = load.join(gen, how="inner")
    return df.loc[C.START:C.END]


def build() -> pd.DataFrame:
    df = core_table()
    df = df.join(S.storage(), how="left")
    df = df.join(S.omie_intraday(), how="inner")  # OMIE defines which hours exist (see step 3)
    df = df.join(S.co2_price(), how="left").join(S.gas_price(), how="left")

    # Step 3: one row per hour. Duplicates come from the 25-contract OMIE day in
    # autumn; missing hours from the 23-contract day in spring (original alignment).
    df = df[~df.index.duplicated(keep="first")].sort_index()
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC", name="time"))
    df[INTERPOLATE] = df[INTERPOLATE].interpolate(method="time")
    df[FORWARD_FILL] = df[FORWARD_FILL].ffill()

    # Step 4 (in the original, flows were added after the gap filling)
    df = df.join(S.interconnector_utilisation(), how="left")
    df[FLOWS] = df[FLOWS].interpolate(method="time")
    df = df.join(S.calendar(df.index))
    return df[COLUMNS]
