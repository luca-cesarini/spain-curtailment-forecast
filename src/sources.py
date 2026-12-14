"""Loaders for each data source. Each returns an hourly DataFrame indexed by UTC time.

The processing follows the course project. Where a source is published in
Spanish local time, `config.FIX_LOCAL_TIME` chooses between the original
handling (local clock time read as UTC) and a proper conversion to UTC.
"""
import re
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
import xarray as xr

from . import config as C

MADRID = "Europe/Madrid"
LAST_HOUR = "2025-04-30 23:00"  # raw downloads run to end of April 2025


# ---------------------------------------------------------------------------
# ENTSO-E: generation, load, pumped storage
# ---------------------------------------------------------------------------
def _entsoe_generation_raw() -> pd.DataFrame:
    files = sorted((C.ENTSOE / "generation").glob("gen_*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    start = pd.to_datetime(df["MTU"].str.split(" - ").str[0], format="%d.%m.%Y %H:%M")
    # Published in CET/CEST: convert to UTC (DST fall-back hours are inferred from order)
    df["time"] = start.dt.tz_localize(MADRID, ambiguous="infer", nonexistent="shift_forward").dt.tz_convert("UTC")
    return df


def generation() -> pd.DataFrame:
    """Hourly solar and onshore wind generation (MW)."""
    df = _entsoe_generation_raw()
    out = pd.DataFrame({
        "time": df["time"],
        "Solar": pd.to_numeric(df["Solar - Actual Aggregated [MW]"], errors="coerce"),
        "Wind_onshore": pd.to_numeric(df["Wind Onshore - Actual Aggregated [MW]"], errors="coerce"),
    })
    out = out.resample("h", on="time").mean()
    return out.loc[:LAST_HOUR]


def pumped_storage_net() -> pd.Series:
    """ENTSO-E hydro pumped storage: generation minus pumping, hourly mean MW."""
    df = _entsoe_generation_raw()
    gen = pd.to_numeric(df["Hydro Pumped Storage - Actual Aggregated [MW]"], errors="coerce")
    pump = pd.to_numeric(df["Hydro Pumped Storage - Actual Consumption [MW]"], errors="coerce")
    s = (gen - pump.fillna(0)).groupby(df["time"]).mean()
    return s.resample("h").mean().rename("storage_flow")


def load() -> pd.Series:
    """Actual total load (MW). The file is published in UTC."""
    frames = []
    for f in sorted((C.ENTSOE / "load").glob("load_tot_dayahead_*.csv")):
        df = pd.read_csv(f)
        frames.append(pd.DataFrame({
            "time": pd.to_datetime(df.iloc[:, 0].str.split(" - ").str[0], format="%d/%m/%Y %H:%M"),
            "load_MW": pd.to_numeric(df["Actual Total Load (MW)"], errors="coerce"),
        }))
    s = pd.concat(frames).sort_values("time").set_index("time")["load_MW"].resample("h").mean().dropna()
    s.index = s.index.tz_localize("UTC")
    return s.loc[:LAST_HOUR]


# ---------------------------------------------------------------------------
# ENTSO-E: cross-border flows and interconnector capacity (published in CET/CEST)
# ---------------------------------------------------------------------------
def _local_mtu_start(mtu: pd.Series, fmt: str) -> pd.Series:
    """Start of the MTU interval, as UTC.

    Original handling (FIX_LOCAL_TIME = False): the local clock time is read as
    UTC. Fixed handling: localise to Europe/Madrid, using the (CET)/(CEST)
    markers ENTSO-E adds on the two DST days, then convert to UTC.
    """
    first = mtu.astype(str).str.split(" - ").str[0]
    marker = first.str.extract(r"\((CET|CEST)\)", expand=False)
    clock = pd.to_datetime(first.str.replace(r"\s*\(.*?\)", "", regex=True), format=fmt)
    if not C.FIX_LOCAL_TIME:
        return clock.dt.tz_localize("UTC")
    return clock.dt.tz_localize(MADRID, ambiguous=(marker == "CEST").to_numpy(),
                                nonexistent="shift_forward").dt.tz_convert("UTC")


def crossborder_flows() -> pd.DataFrame:
    """Net physical flows from Spain's side (MW, positive = export) to France and Portugal."""
    f = pd.read_excel(C.ENTSOE / "crossborder" / "crossborder_2023_2025.xlsx")
    f["time"] = _local_mtu_start(f["MTU"], "%d/%m/%Y %H:%M:%S")
    flow = pd.to_numeric(f["Physical Flow (MW)"], errors="coerce")
    for a, b in [("ES", "FR"), ("FR", "ES"), ("ES", "PT"), ("PT", "ES")]:
        f[f"flow_{a}{b}"] = np.where((f["Out Area"] == f"BZN|{a}") & (f["In Area"] == f"BZN|{b}"), flow, 0.0)
    g = f.groupby("time")[["flow_ESFR", "flow_FRES", "flow_ESPT", "flow_PTES"]].sum()
    return pd.DataFrame({"flow_FR": g["flow_ESFR"] - g["flow_FRES"],
                         "flow_PT": g["flow_ESPT"] - g["flow_PTES"]})


def interconnector_capacity() -> pd.DataFrame:
    """Hourly interconnector capacity by direction (MW): ENTSO-E Forecasted Day-ahead Transfer Capacities [11.1]."""
    raw = pd.read_csv(C.ENTSOE / "capacity" / "intcapacity_2023_2025.csv", header=None)[0]
    parts = raw.str.split(r',(?=(?:[^"]*"[^"]*")*[^"]*$)', expand=True).iloc[1:]
    parts = parts.apply(lambda s: s.str.replace('"', "", regex=False))
    parts.columns = ["MTU", "out", "in", "cap"]
    parts["time"] = _local_mtu_start(parts["MTU"], "%d/%m/%Y %H:%M")
    parts["cap"] = pd.to_numeric(parts["cap"])
    out = {}
    for a, b in [("ES", "FR"), ("ES", "PT"), ("FR", "ES"), ("PT", "ES")]:
        sel = parts[(parts["out"] == f"CTA|{a}") & (parts["in"] == f"CTA|{b}")]
        out[f"intcap_{a}{b}"] = sel.groupby("time")["cap"].max()
    return pd.DataFrame(out)


def interconnector_utilisation() -> pd.DataFrame:
    """Net flows plus utilisation ratios |flow| / capacity in the flow direction, capped at 1."""
    df = crossborder_flows().join(interconnector_capacity(), how="left")
    for c, exp, imp in [("FR", "intcap_ESFR", "intcap_FRES"), ("PT", "intcap_ESPT", "intcap_PTES")]:
        flow = df[f"flow_{c}"]
        ratio = np.where(flow > 0, flow / df[exp], np.where(flow < 0, flow.abs() / df[imp], 0))
        df[f"intratio_{c}"] = pd.Series(ratio, index=df.index).clip(upper=1)
    return df[["flow_FR", "flow_PT", "intratio_FR", "intratio_PT"]]


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------
def storage_balance() -> pd.Series:
    """Daily storage balance from storageflow_2023_2025.xlsx, spread evenly over 24 h.

    The origin of this file is not documented (see README).
    """
    raw = pd.read_excel(C.STORAGE_BALANCE_FILE, header=None).T
    raw.columns = raw.iloc[0]
    raw = raw.iloc[1:]
    daily = pd.Series(pd.to_numeric(raw["Storage balance"]).to_numpy(),
                      index=pd.to_datetime(raw["date"]).dt.tz_localize("UTC"))
    hourly = daily.reindex(pd.date_range(daily.index.min(), daily.index.max() + pd.Timedelta(hours=23),
                                         freq="h", tz="UTC")).ffill() / 24
    return hourly.rename("storage_flow")


def storage() -> pd.Series:
    if C.STORAGE_SOURCE == "entsoe_net":
        return pumped_storage_net()
    return storage_balance()


# ---------------------------------------------------------------------------
# OMIE intraday prices
# ---------------------------------------------------------------------------
_OMIE_COLS = {"Precio mínimo M.C. (EUR/MWh)": "min_price", "Precio máximo M.C. (EUR/MWh)": "max_price",
              "Precio medio M.C. (EUR/MWh)": "mean_price", "Precio marginal MD (EUR/MWh)": "marg_price"}


def _read_omie_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", skiprows=2, decimal=",", encoding="latin-1", engine="python")
    df = df[df["Fecha"].notna()].iloc[:, :6].copy()
    df["Fecha"] = pd.to_datetime(df["Fecha"], format="%d/%m/%Y")
    df["Contrato"] = df["Contrato"].astype(int)
    return df


def omie_intraday() -> pd.DataFrame:
    """Intraday min, max, mean and marginal prices (EUR/MWh) per hourly contract.

    Contract k is the k-th hour of the Spanish local day (23 contracts on the
    spring DST day, 25 in autumn).
    """
    files = sorted(p for p in C.OMIE.rglob("*") if re.fullmatch(r"INT_INTRA_C_MIN_MAX_1_.*\.txt", p.name, re.I))
    df = pd.concat([_read_omie_file(p) for p in files], ignore_index=True)
    offset = pd.to_timedelta(df["Contrato"] - 1, unit="h")
    if C.FIX_LOCAL_TIME:
        midnight = df["Fecha"].dt.tz_localize(MADRID)
        df["time"] = (midnight + offset).dt.tz_convert("UTC")  # adds elapsed hours, so DST days come out right
    else:
        df["time"] = (df["Fecha"] + offset).dt.tz_localize("UTC")
    df = df.sort_values("time", kind="stable").rename(columns=_OMIE_COLS)
    return df.set_index("time")[list(_OMIE_COLS.values())]


# ---------------------------------------------------------------------------
# Fuel and carbon prices (daily -> hourly)
# ---------------------------------------------------------------------------
def gas_price() -> pd.Series:
    """MIBGAS day-ahead gas price (GDAES_D+1, EUR/MWh), repeated over the 24 h of each trading day."""
    g = pd.read_csv(C.MIBGAS_FILE, sep=";")
    g = g[g["Product"] == "GDAES_D+1"]
    daily = pd.Series(g["MIBGAS Daily Price [EUR/MWh]"].to_numpy(),
                      index=pd.to_datetime(g["Trading day"], format="%d/%m/%Y").dt.tz_localize("UTC"))
    hourly = daily.reindex(pd.date_range(daily.index.min(), daily.index.max() + pd.Timedelta(hours=23),
                                         freq="h", tz="UTC")).ffill()
    return hourly.rename("gas_price")


def co2_price() -> pd.Series:
    """EEX EUA primary auction price (EUR/tCO2), carried forward to days without an auction.

    Days before the first auction of 2023 (9 January) take its price.
    """
    c = pd.read_excel(C.EEX_FILE)
    daily = pd.Series(c.iloc[:, 1].to_numpy(), index=pd.to_datetime(c.iloc[:, 0]))
    days = pd.date_range("2023-01-01", C.END[:10], freq="D")
    daily = daily.reindex(days).ffill().bfill()
    daily.index = daily.index.tz_localize("UTC")
    hourly = daily.reindex(pd.date_range(days[0], days[-1] + pd.Timedelta(hours=23), freq="h", tz="UTC")).ffill()
    return hourly.rename("co2_price")


# ---------------------------------------------------------------------------
# ERA5 weather
# ---------------------------------------------------------------------------
def _era5_series(file: str, variables: list[str]) -> pd.DataFrame:
    ds = xr.open_dataset(C.ERA5 / file)
    df = ds[variables].to_dataframe().reset_index()
    df = df.drop(columns=[c for c in ["number", "expver"] if c in df.columns]).set_index("valid_time")
    df.index = pd.to_datetime(df.index, utc=True).round("h")
    return df[variables]


def weather() -> pd.DataFrame:
    """Spain-average hourly weather built by src/weather.py (see that module)."""
    return pd.concat([
        _era5_series("era5_cloud_spain_hourly_2023_2025.nc", ["tcc"]),
        _era5_series("era5_solar_spain_hourly_ghi_2023_2025.nc", ["ghi"]),
        _era5_series("era5_t2m_spain_hourly_2023_2025.nc", ["t2m"]),
        _era5_series("wind100_spain_hourly_features_2023_2025.nc",
                     ["wind100_mean", "wind100_std", "wind100_max", "wind_dir_mean"]),
    ], axis=1, join="inner")


def dewpoint() -> pd.Series:
    """Spain-average 2 m dewpoint (deg C), built by src/weather.py (simple grid mean, as in the original)."""
    s = _era5_series("era5_d2m_spain_hourly_2023_2025.nc", ["Td_C"])["Td_C"]
    return s


def relative_humidity(t2m_c: pd.Series, td_c: pd.Series) -> pd.Series:
    """Magnus formula, clipped to 0-100 %."""
    a = lambda x: 17.625 * x / (243.04 + x)
    rh = 100 * np.exp(a(td_c) - a(t2m_c))
    return rh.clip(0, 100).rename("RH")


# ---------------------------------------------------------------------------
# Calendar
# ---------------------------------------------------------------------------
def calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar features.

    is_holiday: in the original project the check compared time-zone-aware
    timestamps with plain dates, so no hour was ever flagged and the column was
    0 throughout. FIX_HOLIDAYS = False keeps that (results reproduce);
    True flags Spanish national holidays.
    """
    if C.FIX_HOLIDAYS:
        es = holidays.Spain(years=sorted(set(index.year)))
        is_holiday = index.normalize().tz_localize(None).isin(pd.to_datetime(list(es.keys()))).astype(int)
    else:
        is_holiday = np.zeros(len(index), dtype=int)
    return pd.DataFrame({
        "hour": index.hour, "day_of_week": index.dayofweek, "month": index.month,
        "is_weekend": (index.dayofweek >= 5).astype(int),
        "is_holiday": is_holiday,
    }, index=index)
