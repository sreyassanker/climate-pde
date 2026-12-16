#!/usr/bin/env python3
"""
Figure 3: Four-term exploratory diagnostic coefficient maps on the 0.25° block-averaged
grid (5x5 block mean of the 0.05° harmonized archive) across terrestrial land cells using
column-normalized STLSQ (thresholds=(0.10, 0.05, 0.02, 0.01), k>=2):
(a) seasonal forcing amplitude sin(2πt/12); (b) meridional gradient coefficient ∂T*/∂y;
(c) seasonal phase adjustment cos(2πt/12); and (d) R².
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shapereader
from shapely.geometry import box
from PIL import Image as PILImage

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial"]
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common import (
    DATA_PATH,
    DX_NATIVE,
    deriv_y_land,
    land_pixel_standardization,
    load_coarsened_025,
    stlsq,
)

FIGS_PATH = PROJECT_ROOT / "figures"
FIGS_PATH.mkdir(exist_ok=True)
PROJ = ccrs.PlateCarree()
STUDY_LAT = (25, 35)
STUDY_LON = (-95, -65)


def main():
    print("Loading 0.25° coarsened dataset...")
    ds = load_coarsened_025(DATA_PATH)
    T_raw = ds["t2m"].values.astype(np.float64)
    land_mask = ds["land_mask"].values.copy()
    lats = ds.lat.values
    lons = ds.lon.values
    ds.close()

    # Keep all 0.25° terrestrial cells.  Ocean cells stay NaN: no fill value is
    # written, so no ocean cell can enter any derivative stencil.
    nt, ny, nx = T_raw.shape
    T_mu, T_std = land_pixel_standardization(T_raw)
    with np.errstate(invalid="ignore"):
        T = (T_raw - T_mu) / T_std

    dT_dt = np.zeros_like(T)
    dT_dt[1:-1] = (T[2:] - T[:-2]) / 2.0

    t_idx = np.arange(nt, dtype=np.float64)
    s = np.sin(2.0 * np.pi * t_idx / 12.0)
    c = np.cos(2.0 * np.pi * t_idx / 12.0)
    T_y = deriv_y_land(T, land_mask, dy=DX_NATIVE)

    n_features = 4
    feature_names = ["sin(2πt/12)", "cos(2πt/12)", "T", "T_y"]
    coef_maps = np.full((n_features, ny, nx), np.nan)
    r2_map = np.full((ny, nx), np.nan)

    valid_pixels = np.argwhere(land_mask)
    n_valid = len(valid_pixels)
    print(f"Fitting 4-term exploratory diagnostic [sin, cos, T*, dT*/dy] (normalized STLSQ, k>=2) across {n_valid} 0.25° terrestrial cells...")

    for y_i, x_i in valid_pixels:
        X_loc = np.column_stack([s[1:-1], c[1:-1], T[1:-1, y_i, x_i], T_y[1:-1, y_i, x_i]])
        y_loc = dT_dt[1:-1, y_i, x_i]
        coef = stlsq(X_loc, y_loc, thresholds=(0.1, 0.05, 0.02, 0.01), min_support=2)
        yp = X_loc @ coef
        ss_tot = np.sum((y_loc - np.mean(y_loc)) ** 2)
        r2 = 1.0 - np.sum((y_loc - yp) ** 2) / ss_tot if ss_tot > 0 else 0.0
        coef_maps[:, y_i, x_i] = coef
        r2_map[y_i, x_i] = r2

    for i, name in enumerate(feature_names):
        active = np.abs(coef_maps[i]) > 1e-10
        n_act = int(np.sum(active))
        mu_abs = float(np.nanmean(np.abs(coef_maps[i][active]))) if n_act > 0 else 0.0
        mu_signed = float(np.nanmean(coef_maps[i][active])) if n_act > 0 else 0.0
        print(f"  {name:14s}: active in {n_act}/{n_valid} ({100*n_act/n_valid:.1f}%), "
              f"mean|c|={mu_abs:.4f}, mean={mu_signed:+.4f}")
    print(f"  R²: mean={np.nanmean(r2_map):.3f}, median={np.nanmedian(r2_map):.3f}")

    fig = plt.figure(figsize=(7.48, 5.2), facecolor="white")
    p_w, p_h, cb_w, cb_gap = 0.35, 0.34, 0.015, 0.008
    x_left = 0.07
    x_right = x_left + p_w + cb_gap + cb_w + 0.12
    x_positions = [x_left, x_right]
    y_positions = [0.563, 0.08]

    panel_names = [
        ("a  Seasonal forcing amplitude", "b  Meridional gradient coefficient (∂T*/∂y)"),
        ("c  Seasonal phase adjustment", "d  Coefficient of determination (R²)"),
    ]
    panels = [
        (0, coef_maps[0], "RdBu_r", r"month$^{-1}$"),
        (1, coef_maps[3], "RdBu_r", r"deg lat·month$^{-1}$"),
        (2, coef_maps[1], "RdBu_r", r"month$^{-1}$"),
        (3, r2_map, "viridis", r"$R^2$"),
    ]

    states_reader = shapereader.Reader(
        shapereader.natural_earth(resolution="50m", category="cultural", name="admin_1_states_provinces")
    )
    us_states_data = [
        (r.attributes.get("postal", ""), r.attributes.get("name", ""), r.geometry)
        for r in states_reader.records()
        if r.attributes.get("admin") == "United States of America"
    ]

    for idx, (panel_idx, data, cmap, unit_lbl) in enumerate(panels):
        row, col = idx // 2, idx % 2
        x0, y0 = x_positions[col], y_positions[row]

        ax = fig.add_axes([x0, y0, p_w, p_h], projection=PROJ)
        ax.set_extent([STUDY_LON[0], STUDY_LON[1], STUDY_LAT[0], STUDY_LAT[1]], crs=PROJ)
        ax.set_aspect("auto")
        ax.set_facecolor("#DEEBF7")
        ax.add_feature(cfeature.COASTLINE, linewidth=0.4, edgecolor="#5A6B7C", zorder=2)

        bbox_pad = box(STUDY_LON[0] - 1, STUDY_LAT[0] - 1, STUDY_LON[1] + 1, STUDY_LAT[1] + 1)
        usa_geoms = [g for _, _, g in us_states_data if g is not None and g.intersects(bbox_pad)]
        ax.add_geometries(usa_geoms, crs=PROJ, facecolor="none", edgecolor="#4A5B6C", linewidth=0.5, zorder=2)

        bbox = box(STUDY_LON[0], STUDY_LAT[0], STUDY_LON[1], STUDY_LAT[1])
        for abbr, _, geom in us_states_data:
            if geom is None or not abbr or not geom.intersects(bbox):
                continue
            inter = geom.intersection(bbox)
            if inter.is_empty:
                continue
            pt = inter.centroid
            if STUDY_LON[0] + 1.0 < pt.x < STUDY_LON[1] - 1.0 and STUDY_LAT[0] + 1.0 < pt.y < STUDY_LAT[1] - 1.0:
                txt = ax.text(
                    pt.x, pt.y, abbr, transform=PROJ, fontsize=5, fontweight="bold",
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.7),
                )
                txt.set_clip_path(ax.patch)

        data_plot = np.ma.array(data, mask=~land_mask)
        if panel_idx < 3:
            vmax = float(np.nanpercentile(np.abs(data[land_mask]), 95))
            vmin, vmax = -vmax, vmax
        else:
            vmin, vmax = 0.0, 1.0

        im = ax.pcolormesh(lons, lats, data_plot, transform=PROJ, cmap=cmap, vmin=vmin, vmax=vmax,
                           shading="nearest", rasterized=True)
        gl = ax.gridlines(draw_labels=True, linewidth=0.2, color="gray", alpha=0.4, linestyle=":")
        gl.top_labels = True
        gl.right_labels = True
        gl.ylocator = mticker.MultipleLocator(2)
        gl.xlabel_style = {"size": 6, "color": "#444444"}
        gl.ylabel_style = {"size": 6, "color": "#444444", "rotation": 90}

        cbar_ax = fig.add_axes([x0 + p_w + cb_gap, y0, cb_w, p_h])
        cb = fig.colorbar(im, cax=cbar_ax, orientation="vertical")
        cb.ax.tick_params(labelsize=6)
        cb.set_label(unit_lbl, fontsize=6.5)

        fig.text(x0 + (p_w + cb_gap + cb_w) / 2, y0 + p_h + 0.055, panel_names[row][col],
                 fontsize=8, ha="center", va="bottom", fontweight="bold")

    fig.savefig(FIGS_PATH / "fig3_pde_coefficient_maps.png", dpi=600, facecolor="white", transparent=False)
    fig.savefig(FIGS_PATH / "fig3_pde_coefficient_maps.pdf", facecolor="white", transparent=False)
    plt.close(fig)
    PILImage.open(FIGS_PATH / "fig3_pde_coefficient_maps.png").convert("RGB").save(
        FIGS_PATH / "fig3_pde_coefficient_maps.tiff", dpi=(600, 600), compression="tiff_lzw"
    )
    print("Saved fig3_pde_coefficient_maps.{png,pdf,tiff}")


if __name__ == "__main__":
    main()
