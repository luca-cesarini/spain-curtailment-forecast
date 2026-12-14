"""ERA5 preprocessing: yearly raw downloads -> Spain-average hourly series.

This step produces the five `*_spain_*_2023_2025.nc` files in data/raw/era5/, which
the pipeline reads. It needs the raw ERA5 downloads (about 15 files of
30-80 MB, not in the repository; see README for how to download them).

    python -m src.weather

STATUS: rebuilt from the course notebook `2022Model.ipynb`. The dewpoint
step has been run on the raw files and reproduces the saved series; the other
four have not yet been run against the raw files. Run it and compare with the saved series before
relying on it (the comparison is printed at the end).
"""
import numpy as np
import pandas as pd
import xarray as xr

from . import config as C

YEARS = [2023, 2024, 2025]
SPAIN = dict(latitude=slice(44.0, 36.0), longitude=slice(-9.5, 3.5))
PERIOD = slice("2023-01-01", "2025-04-30 23:00")


def _open(prefix: str) -> xr.Dataset:
    files = [C.ERA5 / f"era5_{prefix}_{y}.nc" for y in YEARS]
    ds = xr.open_mfdataset(files, combine="by_coords").sortby("valid_time")
    ds = ds.sel(valid_time=~ds.indexes["valid_time"].duplicated())
    return ds.sel(**SPAIN).sel(valid_time=PERIOD)


def _area_weights(ds):
    return np.cos(np.deg2rad(ds["latitude"]))


def temperature() -> xr.Dataset:
    """2 m temperature (deg C), simple mean over the grid (as in the original)."""
    ds = _open("t2m")
    return (ds["t2m"] - 273.15).mean(dim=["latitude", "longitude"]).to_dataset(name="t2m")


def dewpoint() -> xr.Dataset:
    """2 m dewpoint (deg C), simple mean over the grid (as in the original). Used for humidity."""
    ds = _open("d2m")
    td = ds["d2m"].mean(dim=["latitude", "longitude"]).to_series() - 273.15
    return td.astype("float64").rename("Td_C").to_xarray().to_dataset()


def cloud_cover() -> xr.Dataset:
    """Total cloud cover (0-1), area-weighted mean."""
    ds = _open("cloud")
    return ds[["tcc"]].weighted(_area_weights(ds)).mean(dim=("latitude", "longitude"))


def solar() -> xr.Dataset:
    """Global horizontal irradiance (W/m2), area-weighted mean.

    ERA5 hourly `ssrd` is the energy accumulated over the hour ending at the
    valid time (J/m2), so GHI = ssrd / 3600.
    """
    ds = _open("srrd")
    ghi = (ds["ssrd"] / 3600).rename("ghi")
    return ghi.weighted(_area_weights(ds)).mean(dim=("latitude", "longitude")).to_dataset()


def wind() -> xr.Dataset:
    """100 m wind: area-weighted mean speed, spatial std and max, mean direction.

    The direction is a plain arithmetic mean of angles (kept from the original;
    a circular mean would be more correct, see README).
    """
    ds = _open("uv-wind")
    u, v = ds["u100"], ds["v100"]
    speed = np.sqrt(u**2 + v**2)
    direction = (180 / np.pi * np.arctan2(-u, -v)) % 360
    dims = ("latitude", "longitude")
    return xr.Dataset({
        "wind100_mean": speed.weighted(_area_weights(ds)).mean(dim=dims),
        "wind100_std": speed.std(dim=dims),
        "wind100_max": speed.max(dim=dims),
        "wind_dir_mean": direction.mean(dim=dims),
    })


OUTPUTS = {
    "era5_t2m_spain_hourly_2023_2025.nc": temperature,
    "era5_d2m_spain_hourly_2023_2025.nc": dewpoint,
    "era5_cloud_spain_hourly_2023_2025.nc": cloud_cover,
    "era5_solar_spain_hourly_ghi_2023_2025.nc": solar,
    "wind100_spain_hourly_features_2023_2025.nc": wind,
}


RAW_PREFIX = {"era5_t2m": "t2m", "era5_d2m": "d2m", "era5_cloud": "cloud", "era5_solar": "srrd", "wind100": "uv-wind"}


def main():
    for name, fn in OUTPUTS.items():
        prefix = next(v for k, v in RAW_PREFIX.items() if name.startswith(k))
        if not all((C.ERA5 / f"era5_{prefix}_{y}.nc").exists() for y in YEARS):
            print(f"skip {name}: raw files era5_{prefix}_<year>.nc not found")
            continue
        new = fn().compute()
        target = C.ERA5 / name
        if target.exists():  # compare with the saved series before replacing it
            old = xr.open_dataset(target)
            for var in new.data_vars:
                a = new[var].to_series()
                b = old[var].to_series().reindex(a.index)
                print(f"{name} {var}: max abs difference vs saved file = {float((a - b).abs().max()):.4g}")
            old.close()
            target = target.with_name(target.stem + "_rebuilt.nc")
        new.to_netcdf(target)
        print("wrote", target.relative_to(C.ROOT))


if __name__ == "__main__":
    main()
