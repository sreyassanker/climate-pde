#!/usr/bin/env python3
"""
Figure 6: Forward integration predictive skill at 0.25° ERA5 resolution (3×3 layout).

1. Uses 0.25° block-averaged ERA5 (no 0.25° -> 0.05° upsampling blocks in g–i).
2. Pre-2020-only z-score normalization (months 0–239) for zero test leakage.
3. SARIMA with D=1 seasonal differencing and corrected lead-index alignment.
4. Autonomous coupled (T, q) RK4 rollout (no observed future q fed in).
5. One-sided boundary meridional differences eliminating odd-even 2Δy striping in d.
"""

import sys
import warnings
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
from pmdarima import auto_arima
from statsmodels.tsa.arima.model import ARIMA as sm_ARIMA
from PIL import Image as PILImage

warnings.filterwarnings("ignore")

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial"]
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "src/prediction"))

from common import (
    DATA_PATH,
    DX_NATIVE,
    PATCH_SIZE_025,
    REGIONS,
    deriv_y_2d,
    deriv_y_3d,
    extract_patch,
    load_coarsened_025,
    rk4_step_1d,
    rk4_step_coupled,
)
from arima_baseline import N_STEPS, N_TRAIN, fit_models_pre2020, make_coupled_rhs

FIGS_PATH = PROJECT_ROOT / "figures"
FIGS_PATH.mkdir(exist_ok=True)
REGION_KEYS = ["florida", "ga_al", "carolinas"]
PROJ = ccrs.PlateCarree()


def main():
    print("Computing 0.25° forecast benchmarks for all regions...")
    ds = load_coarsened_025(DATA_PATH)
    all_data = {}

    for rk in REGION_KEYS:
        patch = extract_patch(ds, rk, patch_size=PATCH_SIZE_025)
        T_raw = patch["t2m"].values.astype(np.float64)
        q_raw = patch["q"].values.astype(np.float64)
        lats_p = patch.lat.values
        lons_p = patch.lon.values
        land_mask = patch["land_mask"].values

        # Pre-2020-only normalization
        T_mu, T_sd = float(T_raw[:N_TRAIN].mean()), float(T_raw[:N_TRAIN].std())
        q_mu, q_sd = float(q_raw[:N_TRAIN].mean()), float(q_raw[:N_TRAIN].std())
        T = (T_raw - T_mu) / T_sd
        q = (q_raw - q_mu) / q_sd
        nt, ny, nx = T.shape
        T_avg = T.mean(axis=(1, 2))

        res = auto_arima(
            T_avg[:N_TRAIN], seasonal=True, m=12, D=1,
            start_p=0, max_p=3, start_q=0, max_q=3,
            start_P=0, max_P=2, start_Q=0, max_Q=2,
            trace=False, error_action="ignore", suppress_warnings=True, stepwise=True,
        )
        fit_1x = sm_ARIMA(T_avg[:N_TRAIN], order=res.order, seasonal_order=res.seasonal_order).fit()
        fc_1x = np.asarray(fit_1x.forecast(steps=nt - N_TRAIN)).ravel()

        a_un, (a_pde, b_pde), dT_c, dq_c = fit_models_pre2020(T, q)
        rhs_pde = lambda F, tv: a_pde * np.sin(2.0 * np.pi * tv / 12.0) + b_pde * deriv_y_2d(
            F, dx=DX_NATIVE, boundary="onesided"
        )
        rhs_mv = make_coupled_rhs(dT_c, dq_c)

        # Per-pixel standardized T*×q* coefficient map across patch (on pre-2020)
        tq_map = np.full((ny, nx), np.nan)
        sin_t = np.sin(2.0 * np.pi * np.arange(nt) / 12.0)
        cos_t = np.cos(2.0 * np.pi * np.arange(nt) / 12.0)
        Ty_3d = deriv_y_3d(T, dx=DX_NATIVE, boundary="onesided")
        dT = np.zeros_like(T)
        dT[1:-1] = (T[2:] - T[:-2]) / 2.0
        for yi in range(ny):
            for xi in range(nx):
                if not land_mask[yi, xi]:
                    continue
                Xm = np.column_stack([
                    sin_t[1:N_TRAIN - 1], cos_t[1:N_TRAIN - 1],
                    Ty_3d[1:N_TRAIN - 1, yi, xi], T[1:N_TRAIN - 1, yi, xi],
                    q[1:N_TRAIN - 1, yi, xi], T[1:N_TRAIN - 1, yi, xi] * q[1:N_TRAIN - 1, yi, xi],
                ])
                cm = np.linalg.lstsq(Xm, dT[1:N_TRAIN - 1, yi, xi], rcond=None)[0]
                tq_map[yi, xi] = cm[5]

        starts = list(range(N_TRAIN, nt - N_STEPS))
        all_res = []
        sarima_err2 = [[] for _ in range(N_STEPS + 1)]

        n_sub = 10
        dt_sub = 1.0 / n_sub
        for s in starts:
            moy = np.arange(s) % 12
            clim_hist = np.array([T_avg[:s][moy == m].mean() for m in range(12)])

            Tp = T[s].copy()
            Tm, qm = T[s].copy(), q[s].copy()
            pde_traj, mv_traj = [Tp.copy()], [Tm.copy()]
            for step in range(N_STEPS):
                tm = s + step
                for sub in range(n_sub):
                    tv = tm + sub * dt_sub
                    Tp = rk4_step_1d(Tp, tv, dt_sub, rhs_pde)
                    Tm, qm = rk4_step_coupled(Tm, qm, tv, dt_sub, rhs_mv)
                pde_traj.append(Tp.copy())
                mv_traj.append(Tm.copy())

            pde_traj = np.array(pde_traj)
            mv_traj = np.array(mv_traj)
            act_avg = T[s : s + N_STEPS + 1].mean(axis=(1, 2))
            pde_avg = pde_traj.mean(axis=(1, 2))
            mv_avg = mv_traj.mean(axis=(1, 2))

            rmse_pde = [float(abs(pde_avg[i] - act_avg[i])) for i in range(N_STEPS + 1)]
            rmse_mv = [float(abs(mv_avg[i] - act_avg[i])) for i in range(N_STEPS + 1)]
            rmse_per = [float(abs(T_avg[s] - act_avg[i])) for i in range(N_STEPS + 1)]
            rmse_clim = [float(abs(clim_hist[(s + i) % 12] - act_avg[i])) for i in range(N_STEPS + 1)]

            for i in range(1, N_STEPS + 1):
                sarima_err2[i].append((fc_1x[s - N_TRAIN + i] - act_avg[i]) ** 2)

            all_res.append({
                "rmse_pde": rmse_pde,
                "rmse_mv": rmse_mv,
                "rmse_persist": rmse_per,
                "rmse_clim": rmse_clim,
                "pde_err_map": pde_traj[6] - T[s + 6] if s == starts[0] else None,
            })

        sarima_rmse = [0.0] + [float(np.sqrt(np.mean(sarima_err2[i]))) for i in range(1, N_STEPS + 1)]
        all_data[rk] = {
            "all_res": all_res,
            "sarima_rmse": sarima_rmse,
            "lats": lats_p,
            "lons": lons_p,
            "land_mask": land_mask,
            "tq_map": tq_map,
        }
        print(f"  {rk}: SARIMA{res.order}x{res.seasonal_order} | "
              f"L6 PDE={np.sqrt(np.mean([r['rmse_pde'][6]**2 for r in all_res])):.3f}, "
              f"MV={np.sqrt(np.mean([r['rmse_mv'][6]**2 for r in all_res])):.3f}, "
              f"SARIMA={sarima_rmse[6]:.3f}, Clim={np.sqrt(np.mean([r['rmse_clim'][6]**2 for r in all_res])):.3f}")

    ds.close()

    vmax_row1 = max(float(np.nanmax(np.abs(ad["all_res"][0]["pde_err_map"]))) for ad in all_data.values())
    vmax_row2 = max(float(np.nanmax(np.abs(ad["tq_map"]))) for ad in all_data.values())

    fig = plt.figure(figsize=(7.48, 7.55), facecolor="white")
    gs = fig.add_gridspec(3, 3, left=0.065, right=0.88, bottom=0.075, top=0.905,
                          wspace=0.24, hspace=0.35, height_ratios=[1, 1.12, 1.12])
    leads = np.arange(13)
    all_axes = [[None, None, None] for _ in range(3)]
    row1_mappable = [None, None, None]
    row2_mappable = [None, None, None]

    states_reader = shapereader.Reader(
        shapereader.natural_earth(resolution="50m", category="cultural", name="admin_1_states_provinces")
    )
    us_states_data = [
        (r.attributes.get("postal", ""), r.attributes.get("name", ""), r.geometry)
        for r in states_reader.records()
        if r.attributes.get("admin") == "United States of America"
    ]

    def add_map_layers(ax, ad):
        ax.set_facecolor("#DEEBF7")
        ax.add_feature(cfeature.COASTLINE, linewidth=0.60, edgecolor="#2C3E50", alpha=0.65, zorder=3)
        lon_min, lon_max = ad["lons"].min() - 0.125, ad["lons"].max() + 0.125
        lat_min, lat_max = ad["lats"].min() - 0.125, ad["lats"].max() + 0.125
        bbox_sub = box(lon_min - 0.5, lat_min - 0.5, lon_max + 0.5, lat_max + 0.5)
        usa_geoms = [g for _, _, g in us_states_data if g is not None and g.intersects(bbox_sub)]
        ax.add_geometries(usa_geoms, crs=PROJ, facecolor="none", edgecolor="#2C3E50",
                          linewidth=0.65, linestyle="--", alpha=0.65, zorder=3)
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=PROJ)

    def annotate_cells(ax, lons, lats, data, vmax, mask=None):
        """Place centered 2-decimal values on each 0.25 deg grid cell with adaptive contrast."""
        for r_i in range(len(lats)):
            for c_i in range(len(lons)):
                if mask is not None and not mask[r_i, c_i]:
                    continue
                val = float(data[r_i, c_i])
                if not np.isfinite(val):
                    continue
                disp_val = 0.0 if abs(val) < 0.005 else val
                txt_color = "white" if abs(val) / vmax > 0.56 else "#111111"
                ax.text(
                    float(lons[c_i]), float(lats[r_i]), f"{disp_val:.2f}",
                    transform=PROJ, fontsize=4.9, fontweight="bold",
                    color=txt_color, ha="center", va="center", zorder=5,
                )

    for idx, rk in enumerate(REGION_KEYS):
        ad = all_data[rk]
        r_all = ad["all_res"]
        ax = fig.add_subplot(gs[0, idx])

        pde_c = np.sqrt(np.mean(np.array([r["rmse_pde"] for r in r_all]) ** 2, axis=0))
        mv_c = np.sqrt(np.mean(np.array([r["rmse_mv"] for r in r_all]) ** 2, axis=0))
        per_c = np.sqrt(np.mean(np.array([r["rmse_persist"] for r in r_all]) ** 2, axis=0))
        clim_c = np.sqrt(np.mean(np.array([r["rmse_clim"] for r in r_all]) ** 2, axis=0))

        for r in r_all:
            ax.plot(leads, r["rmse_pde"], "-", color="#0072B2", alpha=0.10, lw=0.5)
            ax.plot(leads, r["rmse_mv"], "-", color="#009E73", alpha=0.10, lw=0.5)
            ax.plot(leads, r["rmse_persist"], "-", color="#D55E00", alpha=0.10, lw=0.5)

        ax.plot(leads, pde_c, "-o", color="#0072B2", lw=1.2, label="Single-variable PDE", markersize=2)
        ax.plot(leads, mv_c, "-s", color="#009E73", lw=1.2, label="Autonomous coupled PDE", markersize=2)
        ax.plot(leads, ad["sarima_rmse"], "-d", color="#CC79A7", lw=1.2, label="SARIMA (D=1, fit-once)", markersize=2)
        ax.plot(leads, per_c, "--^", color="#D55E00", lw=1.2, label="Persistence", markersize=2)
        ax.plot(leads, clim_c, ":", color="#000000", lw=1.2, label="Climatology (walk-fwd)", markersize=2)

        ax.set_xlim(0, 12)
        ax.tick_params(labelsize=6)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(4))
        ax.grid(True, alpha=0.25, linewidth=0.3)
        if idx == 0:
            ax.set_ylabel("RMSE (σ)", fontsize=6)
            ax.legend(fontsize=4.8, loc="upper left", framealpha=0.85, edgecolor="#CCCCCC")
        ax.set_xlabel("Lead (months)", fontsize=6)
        ax.set_title(["Florida", "GA/AL", "Carolinas"][idx], fontsize=7.5, fontweight="bold", pad=6)
        all_axes[0][idx] = ax

        ax1 = fig.add_subplot(gs[1, idx], projection=PROJ)
        all_axes[1][idx] = ax1
        add_map_layers(ax1, ad)
        row1_mappable[idx] = ax1.pcolormesh(
            ad["lons"], ad["lats"], r_all[0]["pde_err_map"], transform=PROJ, cmap="RdBu_r",
            vmin=-vmax_row1, vmax=vmax_row1, shading="nearest", rasterized=True
        )
        annotate_cells(ax1, ad["lons"], ad["lats"], r_all[0]["pde_err_map"], vmax_row1)
        gl = ax1.gridlines(draw_labels=True, linewidth=0.15, color="gray", alpha=0.35, linestyle=":")
        gl.top_labels = False
        gl.right_labels = False
        gl.xlocator = mticker.MultipleLocator(0.5)
        gl.ylocator = mticker.MultipleLocator(0.5)
        gl.xlabel_style = {"size": 5, "color": "#444444"}
        gl.ylabel_style = {"size": 5, "color": "#444444", "rotation": 90}

        ax2 = fig.add_subplot(gs[2, idx], projection=PROJ)
        all_axes[2][idx] = ax2
        add_map_layers(ax2, ad)
        row2_mappable[idx] = ax2.pcolormesh(
            ad["lons"], ad["lats"], np.ma.array(ad["tq_map"], mask=~ad["land_mask"]),
            transform=PROJ, cmap="RdBu_r", vmin=-vmax_row2, vmax=vmax_row2,
            shading="nearest", rasterized=True
        )
        annotate_cells(ax2, ad["lons"], ad["lats"], ad["tq_map"], vmax_row2, mask=ad["land_mask"])
        gl2 = ax2.gridlines(draw_labels=True, linewidth=0.15, color="gray", alpha=0.35, linestyle=":")
        gl2.top_labels = False
        gl2.right_labels = False
        gl2.xlocator = mticker.MultipleLocator(0.5)
        gl2.ylocator = mticker.MultipleLocator(0.5)
        gl2.xlabel_style = {"size": 5, "color": "#444444"}
        gl2.ylabel_style = {"size": 5, "color": "#444444", "rotation": 90}

    r0_bot = all_axes[0][1].get_position().y0
    r1_o = all_axes[1][1].get_position()
    r2_o = all_axes[2][1].get_position()
    shift1 = 0.62 / 2.54 / fig.get_figheight()
    shift2 = 0.86 / 2.54 / fig.get_figheight()
    for col in range(3):
        p1 = all_axes[1][col].get_position()
        all_axes[1][col].set_position([p1.x0, p1.y0 - shift1, p1.width, p1.height])
        p2 = all_axes[2][col].get_position()
        all_axes[2][col].set_position([p2.x0, p2.y0 - shift2, p2.width, p2.height])

    panel_letters = "abcdefghi"
    state_border_tags = {
        0: [(0.50, "FL")],
        1: [(0.25, "AL"), (0.72, "GA")],
        2: [(0.42, "SC"), (0.87, "NC")],
    }
    for pi in range(9):
        row, col = pi // 3, pi % 3
        ax = all_axes[row][col]
        pos = ax.get_position()
        if row == 0:
            fig.text(pos.x0 - 0.012, pos.y1 + 0.008, panel_letters[pi],
                     fontsize=8.5, fontweight="bold", ha="left", va="bottom", transform=fig.transFigure)
        else:
            fig.text(pos.x0 - 0.012, pos.y1 + 0.004, panel_letters[pi],
                     fontsize=8.5, fontweight="bold", ha="left", va="bottom", transform=fig.transFigure)
            for x_rel, st_lbl in state_border_tags[col]:
                fig.text(pos.x0 + x_rel * pos.width, pos.y1 + 0.004, st_lbl,
                         fontsize=6.5, fontweight="bold", color="#34495E",
                         ha="center", va="bottom", transform=fig.transFigure)

    r1_top = r1_o.y1 - shift1
    r2_top = r2_o.y1 - shift2
    fig.text(0.472, r1_top + 0.028,
             "6-Month Lead Error (σ)", fontsize=7.5, fontweight="bold", ha="center", va="bottom", transform=fig.transFigure)
    fig.text(0.472, r2_top + 0.028,
             r"Standardized T*×q* Coefficient (month$^{-1}$)", fontsize=7.5, fontweight="bold", ha="center", va="bottom", transform=fig.transFigure)
    fig.text(0.472, all_axes[0][1].get_position().y1 + 0.036,
             "Forecast RMSE (σ)", fontsize=7.5, fontweight="bold", ha="center", va="bottom", transform=fig.transFigure)

    cb1_ax = fig.add_axes([0.90, r1_o.y0 - shift1, 0.015, r1_o.y1 - r1_o.y0])
    cb1 = fig.colorbar(row1_mappable[0], cax=cb1_ax, orientation="vertical")
    cb1.ax.tick_params(labelsize=5)
    cb1.set_label("Error (σ)", fontsize=5, labelpad=1)

    cb2_ax = fig.add_axes([0.90, r2_o.y0 - shift2, 0.015, r2_o.y1 - r2_o.y0])
    cb2 = fig.colorbar(row2_mappable[0], cax=cb2_ax, orientation="vertical")
    cb2.ax.tick_params(labelsize=5)
    cb2.set_label(r"T*×q* coeff (month$^{-1}$)", fontsize=5, labelpad=1)

    fig.savefig(FIGS_PATH / "fig6_forward_skill.png", dpi=600, facecolor="white", transparent=False)
    fig.savefig(FIGS_PATH / "fig6_forward_skill.pdf", facecolor="white", transparent=False)
    plt.close(fig)
    PILImage.open(FIGS_PATH / "fig6_forward_skill.png").convert("RGB").save(
        FIGS_PATH / "fig6_forward_skill.tiff", dpi=(600, 600), compression="tiff_lzw"
    )
    print("Saved fig6_forward_skill.{png,pdf,tiff}")


if __name__ == "__main__":
    main()
