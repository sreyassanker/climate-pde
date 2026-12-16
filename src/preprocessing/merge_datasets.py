#!/usr/bin/env python3
"""
Harmonize and merge CHIRPS precipitation, ERA5 atmospheric variables, and MODIS LST
into the unified analysis dataset (data/climate_multivariate.nc) on a common 0.05° grid.
"""

import xarray as xr, numpy as np
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]

FINAL = PROJECT_ROOT / "data/climate_multivariate.nc"
FINAL.parent.mkdir(exist_ok=True)

if __name__ == "__main__":
    print("Loading datasets...")
    c = xr.open_dataset(str(PROJECT_ROOT / "data/chirps/chirps_monthly_2000-2023.nc")).rename(
        {"latitude": "lat", "longitude": "lon", "precipitation": "precip"}
    )
    e = xr.open_dataset(str(PROJECT_ROOT / "data/era5/era5_monthly_2000-2023.nc")).rename(
        {"latitude": "lat", "longitude": "lon"}
    )
    m = xr.open_dataset(str(PROJECT_ROOT / "data/modis/modis_lst_monthly_2000-2023.nc"))

    # Use CHIRPS grid as reference (convert to float64 for precision matching)
    ref_lat = c.lat.astype("float64").values
    ref_lon = c.lon.astype("float64").values

    # Regrid MODIS to CHIRPS grid
    m = m.reindex(lat=m.lat[::-1])  # ascending
    m = m.interp(lat=ref_lat, lon=ref_lon, method="linear")

    c = c.assign_coords(lat=ref_lat, lon=ref_lon)[["precip"]]
    e = e.assign_coords(lat=ref_lat, lon=ref_lon)[["t2m", "tp", "q"]]
    m = m.assign_coords(lat=ref_lat, lon=ref_lon)[["lst_day_mod11c3", "lst_night_mod11c3", "lst_day_myd11c3", "lst_night_myd11c3"]]

    # Merge — align coordinates
    merged = xr.merge([c, e, m], join="inner")
    print(f"Merged: {dict(merged.dims)}")

    # Cast all to float32 for compactness
    for v in merged.data_vars:
        merged[v] = merged[v].astype("float32")

    # ------------------------------------------------------------------ #
    # I-06 / I-23: the merge inherited the CHIRPS global attrs and copied GRIB
    # metadata from ERA5 d2m onto q.  Replace both with accurate metadata.
    # ------------------------------------------------------------------ #
    for v in merged.data_vars:
        merged[v].attrs = {}

    merged.attrs = dict(
        title="Climate-PDE harmonized multivariate analysis dataset (SE USA)",
        summary=(
            "ERA5 monthly reanalysis, CHIRPS v2.0 precipitation and MODIS "
            "MOD11C3/MYD11C3 v061 land-surface temperature, harmonized onto one "
            "0.05 degree grid.  The 0.25 degree analysis fields are 5x5 block "
            "means of this archive, not native ERA5 0.25 degree values."
        ),
        Conventions="CF-1.6",
        source_era5=(
            "ERA5 monthly averaged reanalysis (Copernicus CDS), 0.25 deg, "
            "bilinearly interpolated to the 0.05 deg grid"
        ),
        source_chirps="CHIRPS v2.0 monthly precipitation",
        source_modis=(
            "MODIS MOD11C3 (Terra) and MYD11C3 (Aqua), Collection 6.1, "
            "monthly land-surface temperature"
        ),
        grid=(
            "0.05 deg lon/lat, 200 lat x 600 lon cells, CHIRPS cell centres "
            "(25.025-34.975 N, -94.975 to -65.025 E)"
        ),
        period="2000-01 to 2023-12 (288 months)",
        history=(
            "Created by src/preprocessing/merge_datasets.py from the CHIRPS, "
            "ERA5 and MODIS intermediates"
        ),
        references=(
            "ERA5: Hersbach et al. 2020; CHIRPS: Funk et al. 2015; "
            "MODIS LST: Wan et al. 2021 (MOD11C3/MYD11C3 v061)"
        ),
    )

    merged["t2m"].attrs.update(
        units="K",
        standard_name="air_temperature",
        long_name="2 metre air temperature (ERA5)",
    )
    merged["tp"].attrs.update(
        units="m day-1",
        long_name="Total precipitation (monthly mean daily rate, archived)",
    )
    merged["q"].attrs.update(
        units="kg kg-1",
        standard_name="specific_humidity",
        long_name=(
            "2 metre specific humidity (derived from ERA5 d2m via "
            "Magnus-Tetens at 1013.25 hPa)"
        ),
    )
    # CHIRPS is a monthly accumulation, not a convective rate.
    merged["precip"].attrs.update(
        units="mm month-1",
        long_name="CHIRPS v2.0 monthly precipitation total",
    )
    for name, long_name in (
        ("lst_day_mod11c3", "MODIS Terra (MOD11C3 v061) daytime land-surface temperature"),
        ("lst_night_mod11c3", "MODIS Terra (MOD11C3 v061) nighttime land-surface temperature"),
        ("lst_day_myd11c3", "MODIS Aqua (MYD11C3 v061) daytime land-surface temperature"),
        ("lst_night_myd11c3", "MODIS Aqua (MYD11C3 v061) nighttime land-surface temperature"),
    ):
        merged[name].attrs.update(
            units="K", standard_name="surface_temperature", long_name=long_name
        )
    merged["lat"].attrs.update(
        units="degrees_north", standard_name="latitude", long_name="latitude", axis="Y"
    )
    merged["lon"].attrs.update(
        units="degrees_east", standard_name="longitude", long_name="longitude", axis="X"
    )

    merged.to_netcdf(FINAL, encoding={
        v: {"zlib": True, "complevel": 4} for v in merged.data_vars
    })
    for d in [c, e, m]:
        d.close()
    merged.close()

    size = FINAL.stat().st_size / 1e6
    print(f"\n[SUCCESS] {FINAL} ({size:.1f} MB)")
    print(f"  Dims: time={merged.time.shape[0]}, lat={merged.lat.shape[0]}, lon={merged.lon.shape[0]}")
    print(f"  Vars: {list(merged.data_vars)}")
