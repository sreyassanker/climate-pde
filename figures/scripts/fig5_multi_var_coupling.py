#!/usr/bin/env python3
"""
Figure 5: Standardized multi-variable PDE coefficient maps at 0.25° resolution
across terrestrial land cells (2000–2023):
Standardizing T* and q* per pixel eliminates the raw Kelvin collinearity
(r=0.99998 -> r~0.120) and removes 0.25° -> 0.05° interpolation artifacts.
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
    q_raw = ds["q"].values.astype(np.float64)
    land_mask = ds["land_mask"].values.copy()
    lats = ds.lat.values
    lons = ds.lon.values
    ds.close()

    # Keep all 0.25° terrestrial cells.  Ocean cells stay NaN: no fill value is
    # written, so no ocean cell can enter any derivative stencil.
    nt, ny, nx = T_raw.shape
    T_mu, T_sd = land_pixel_standardization(T_raw)
    q_mu, q_sd = land_pixel_standardization(q_raw)

    with np.errstate(invalid="ignore"):
        T = (T_raw - T_mu) / T_sd
        q = (q_raw - q_mu) / q_sd

    dT_dt = np.zeros_like(T)
    dT_dt[1:-1] = (T[2:] - T[:-2]) / 2.0

    t_idx = np.arange(nt, dtype=np.float64)
    s = np.sin(2.0 * np.pi * t_idx / 12.0)
    c = np.cos(2.0 * np.pi * t_idx / 12.0)
    T_y = deriv_y_land(T, land_mask, dy=DX_NATIVE)

    multi_coef = np.full((6, ny, nx), np.nan)
    r2_single = np.full((ny, nx), np.nan)
    r2_multi = np.full((ny, nx), np.nan)
    corrs = []
    conds = []

    valid = np.argwhere(land_mask)
    for y_i, x_i in valid:
        T_p = T[1:-1, y_i, x_i]
        Ty_p = T_y[1:-1, y_i, x_i]
        q_p = q[1:-1, y_i, x_i]
        y_g = dT_dt[1:-1, y_i, x_i]

        corrs.append(np.corrcoef(q_p, T_p * q_p)[0, 1])

        X_s = np.column_stack([s[1:-1], c[1:-1], Ty_p])
        cs = np.linalg.lstsq(X_s, y_g, rcond=None)[0]
        yp_s = X_s @ cs
        ss_tot = np.sum((y_g - y_g.mean()) ** 2)
        r2_single[y_i, x_i] = 1.0 - np.sum((y_g - yp_s) ** 2) / ss_tot

        X_m = np.column_stack([s[1:-1], c[1:-1], Ty_p, T_p, q_p, T_p * q_p])
        conds.append(np.linalg.cond(X_m))
        cm = np.linalg.lstsq(X_m, y_g, rcond=None)[0]
        multi_coef[:, y_i, x_i] = cm
        yp_m = X_m @ cm
        r2_multi[y_i, x_i] = 1.0 - np.sum((y_g - yp_m) ** 2) / ss_tot

    r2_imp = r2_multi - r2_single
    print(f"Standardized T*, q* diagnostics across {len(valid)} 0.25° cells:")
    print(f"  mean corr(q*, T*·q*) = {np.mean(corrs):.3f}, median cond(X_m) = {np.median(conds):.1f}")
    print(f"  T* mean={np.nanmean(multi_coef[3]):+.4f}, q* mean={np.nanmean(multi_coef[4]):+.4f}, "
          f"T*·q* mean={np.nanmean(multi_coef[5]):+.4f}")
    print(f"  ΔR²: mean={np.nanmean(r2_imp):+.4f}, max={np.nanmax(r2_imp):+.4f}")

    t_vals, q_vals, tq_vals = multi_coef[3], multi_coef[4], multi_coef[5]
    lims = [float(np.nanpercentile(np.abs(v[land_mask]), 95)) for v in (t_vals, q_vals, tq_vals, r2_imp)]

    fig = plt.figure(figsize=(7.48, 5.2), facecolor="white")
    p_w, p_h, cb_w, cb_gap = 0.33, 0.34, 0.015, 0.008
    x_left = 0.07
    x_right = x_left + p_w + cb_gap + cb_w + 0.12
    x_positions = [x_left, x_right]
    y_positions = [0.563, 0.08]

    panel_names = [
        ("a  Standardized temperature (T*)", "b  Standardized humidity (q*)"),
        ("c  Interaction term (T* × q*)", "d  R² improvement (ΔR²)"),
    ]
    panels = [
        (0, t_vals, r"month$^{-1}$", lims[0]),
        (1, q_vals, r"month$^{-1}$", lims[1]),
        (2, tq_vals, r"month$^{-1}$", lims[2]),
        (3, r2_imp, r"$\Delta R^2$", lims[3]),
    ]

    states_reader = shapereader.Reader(
        shapereader.natural_earth(resolution="50m", category="cultural", name="admin_1_states_provinces")
    )
    us_states_data = [
        (r.attributes.get("postal", ""), r.attributes.get("name", ""), r.geometry)
        for r in states_reader.records()
        if r.attributes.get("admin") == "United States of America"
    ]

    for idx, (panel_idx, data, unit_lbl, lim) in enumerate(panels):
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
        im = ax.pcolormesh(lons, lats, data_plot, transform=PROJ, cmap="RdBu_r",
                           vmin=-lim, vmax=lim, shading="nearest", rasterized=True)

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

    fig.savefig(FIGS_PATH / "fig5_multi_var_coupling.png", dpi=600, facecolor="white", transparent=False)
    fig.savefig(FIGS_PATH / "fig5_multi_var_coupling.pdf", facecolor="white", transparent=False)
    plt.close(fig)
    PILImage.open(FIGS_PATH / "fig5_multi_var_coupling.png").convert("RGB").save(
        FIGS_PATH / "fig5_multi_var_coupling.tiff", dpi=(600, 600), compression="tiff_lzw"
    )
    print("Saved fig5_multi_var_coupling.{png,pdf,tiff}")


if __name__ == "__main__":
    main()
