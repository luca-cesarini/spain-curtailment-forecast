"""Curtailment proxy, system indicators, lags, rolling means and targets."""
import pandas as pd

from . import config as C


def add_curtailment_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Curtailment proxy and system indicators (as defined in the course project).

    The target is a proxy: an hour counts as a curtailment hour when the OMIE
    intraday mean price is negative. It is not measured curtailment.
    """
    df = df.copy()
    df["curtailment_flag"] = (df["mean_price"] < 0).astype(int)
    df["curtailment_intensity"] = df["mean_price"].clip(upper=0).abs()
    df["renewable_surplus"] = df["Solar"] + df["Wind_onshore"] - df["load_MW"]
    df["export_blocked_FR"] = (df["intratio_FR"] > C.EXPORT_BLOCKED_THRESHOLD).astype(int)
    df["export_blocked_PT"] = (df["intratio_PT"] > C.EXPORT_BLOCKED_THRESHOLD).astype(int)
    # Kept as in the original. Note: replace(0, 1) adds 1 in every hour with a
    # non-negative price, so the intensity term is 1 for most hours (see README).
    df["curtailment_pressure"] = (
        df["renewable_surplus"].clip(lower=0) / df["load_MW"].replace(0, 1)
        + df["curtailment_intensity"].replace(0, 1)
        + df["export_blocked_FR"]
        + df["export_blocked_PT"]
    )
    return df


def add_lags_and_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Lags, rolling means and t+h targets. All are computed on the full hourly series."""
    df = df.copy()
    new = {}
    for col, name in [("Solar", "Solar"), ("Wind_onshore", "Wind"), ("load_MW", "load")]:
        for h_name, h in C.HORIZONS.items():
            new[f"{name}_t{h}"] = df[col].shift(-h)
        for lag in C.GEN_LAGS:
            new[f"{col}_lag{lag}"] = df[col].shift(lag)
        for w in C.ROLL_WINDOWS:
            new[f"{col}_roll{w}"] = df[col].rolling(w).mean()
    for col in C.WEATHER_VARS:
        for lag in C.WEATHER_LAGS:
            new[f"{col}_lag{lag}"] = df[col].shift(lag)
    for h_name, h in C.HORIZONS.items():
        new[f"curt_flag_t{h}"] = df["curtailment_flag"].shift(-h)
    for lag in C.CURT_LAGS:
        new[f"curt_flag_lag{lag}"] = df["curtailment_flag"].shift(lag)
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def weather_features() -> list[str]:
    cols = []
    for col in C.WEATHER_VARS:
        cols += [col] + [f"{col}_lag{lag}" for lag in C.WEATHER_LAGS]
    return cols


def forecast_features(target_col: str) -> list[str]:
    """Features for the solar, wind and load forecasts."""
    return (
        weather_features()
        + [f"{target_col}_lag{lag}" for lag in C.GEN_LAGS]
        + [f"{target_col}_roll{w}" for w in C.ROLL_WINDOWS]
        + ["hour", "day_of_week", "month"]
    )


def curtailment_features() -> list[str]:
    """Features for the curtailment classifiers (same list for 1h and 3h)."""
    return (
        ["Solar", "Wind_onshore", "load_MW"]
        + weather_features()
        + ["storage_flow", "flow_FR", "flow_PT", "intratio_FR", "intratio_PT", "renewable_surplus",
           "export_blocked_FR", "export_blocked_PT", "curtailment_pressure",
           "min_price", "max_price", "mean_price", "marg_price", "co2_price", "gas_price",
           "hour", "day_of_week", "month", "is_weekend", "is_holiday"]
        + [f"curt_flag_lag{lag}" for lag in C.CURT_LAGS]
    )
