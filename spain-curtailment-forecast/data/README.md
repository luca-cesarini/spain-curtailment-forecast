# Data

All times are handled in UTC. Period: 1 January 2023 to 17 March 2025 (raw downloads run to 30 April 2025).

## What is in the repository

| Folder | Content | Source | Licence / terms |
|---|---|---|---|
| `raw/entsoe/generation/` | Actual generation per production type, Spain, 15 min (`gen_2023.csv` ... `gen_2025.csv`) | [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) | Open data, attribution to ENTSO-E |
| `raw/entsoe/load/` | Actual total load, Spain (BZN\|ES), 15 min, UTC | ENTSO-E | as above |
| `raw/entsoe/crossborder/` | Cross-border physical flows ES-FR and ES-PT, hourly, CET/CEST | ENTSO-E | as above |
| `raw/entsoe/capacity/` | Forecasted Day-ahead Transfer Capacities [11.1] by direction (CTA\|ES, CTA\|FR, CTA\|PT), hourly, CET/CEST | ENTSO-E | as above |
| `raw/entsoe/storage/` | Hydro pumped storage, 15 min; installed capacity | ENTSO-E | as above |
| `raw/storage/storageflow_2023_2025.xlsx` | Daily storage balance used as the `storage_flow` feature | Unclear (see below) | Own processing |
| `raw/era5/*_spain_hourly_2023_2025.nc` | Spain-average hourly 2 m temperature, dewpoint, cloud cover, GHI and 100 m wind | Copernicus ERA5, own processing (`src/weather.py`) | Contains modified Copernicus Climate Change Service information (2025) |

## What you need to download yourself

These files are not redistributed here. Put them in the folders shown, with these names.

**OMIE intraday prices** → `raw/omie/intraprice_<year>/intraprice_<MM>_<year>/INT_INTRA_C_MIN_MAX_1_<DD>_<MM>_<YYYY>_<DD>_<MM>_<YYYY>.TXT`
[OMIE](https://www.omie.es/) market results, intraday market: minimum, maximum and weighted average price per contract (one file per day, 1 Jan 2023 - 17 Mar 2025). The pipeline searches the folder recursively, so the sub-folders are optional.

**MIBGAS gas price** → `raw/mibgas/gas_2023_2025.csv`
[MIBGAS](https://www.mibgas.es/) daily prices, semicolon-separated, columns `Trading day;Product;MIBGAS Daily Price [EUR/MWh]`. The pipeline uses product `GDAES_D+1` (day-ahead, Spanish virtual trading point).

**EEX carbon price** → `raw/eex/carbonprice_2023_2025.xlsx`
[EEX](https://www.eex.com/) EUA primary auction results (Emission Spot Primary Market Auction Report), auction date and price (EUR/tCO2) in the first two columns.

**ERA5 raw files** (only to rebuild the weather series with `python -m src.weather`) → `raw/era5/era5_<var>_<year>.nc`
[Copernicus Climate Data Store](https://cds.climate.copernicus.eu/), *ERA5 hourly data on single levels*, area 44N, -9.5E, 36N, 3.5E, years 2023-2025:
`t2m` (2 m temperature), `d2m` (2 m dewpoint), `cloud` (total cloud cover), `srrd` (surface solar radiation downwards), `uv-wind` (100 m u and v wind).

## Notes on specific inputs

- **Curtailment target.** There is no public hourly curtailment series for Spain in this dataset. The target is a proxy: an hour with a negative OMIE intraday mean price.
- **Storage balance.** The daily `storageflow_2023_2025.xlsx` was prepared during the course project. It follows ENTSO-E pumped-storage generation and pumping closely (R² = 0.91 on daily values) but its exact construction is not documented. `--storage entsoe_net` replaces it with ENTSO-E pumped-storage generation minus pumping.
- **Local time.** Cross-border flows, capacities and OMIE prices are published in Spanish local time. The default reproduces the course project, which read them as UTC; `--fix-local-time` converts them.
