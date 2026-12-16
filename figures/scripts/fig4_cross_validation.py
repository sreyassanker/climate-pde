#!/usr/bin/env python3
"""
Figure 4: Non-leaking physical-unit (K/month) spatial cross-validation hexbin plots
on 0.25° block-averaged ERA5 across Florida, GA/AL, and Carolinas subregions.
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial"]
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "src/discovery"))

from common import DATA_PATH, DX_NATIVE, PATCH_SIZE_025, REGIONS, extract_patch, load_coarsened_025
from validate_pde import _fit_patch, evaluate_transfer

FIGS_PATH = PROJECT_ROOT / "figures"
FIGS_PATH.mkdir(exist_ok=True)


def main():
    print("=" * 60)
    print("Fig 4: Non-Leaking Physical-Unit Spatial Cross-Validation (0.25°)")
    print("=" * 60)

    ds = load_coarsened_025(DATA_PATH)
    region_keys = ["florida", "ga_al", "carolinas"]
    rlabels = [REGIONS[k]["label"] for k in region_keys]

    models = {}
    for reg in region_keys:
        patch = extract_patch(ds, reg, patch_size=PATCH_SIZE_025)
        models[reg] = _fit_patch(patch, dx=DX_NATIVE, min_support=1)

    all_results = {}
    for train in region_keys:
        for test in region_keys:
            patch_te = extract_patch(ds, test, patch_size=PATCH_SIZE_025)
            rmse, r2, ya, yp = evaluate_transfer(patch_te, models[train], mode="physical", dx=DX_NATIVE)
            all_results[f"{train}_{test}"] = {"rmse": rmse, "r2": r2, "actual": ya, "pred": yp}
            print(f"  {train} -> {test}: RMSE={rmse:.3f} K/mo, R²={r2:.2f}")
    ds.close()

    fig = plt.figure(figsize=(7.48, 7.0), facecolor="white")
    gs = fig.add_gridspec(3, 4, width_ratios=[1, 1, 1, 0.04], hspace=0.35, wspace=0.30,
                          left=0.09, right=0.90, bottom=0.10, top=0.95)
    cmap = plt.cm.Blues
    cmap.set_bad("white")

    hb = None
    panel_letters = "abcdefghi"
    for i, train in enumerate(region_keys):
        for j, test in enumerate(region_keys):
            ax = fig.add_subplot(gs[i, j])
            r = all_results[f"{train}_{test}"]
            ya, yp = r["actual"], r["pred"]
            lim = max(np.abs(ya).max(), np.abs(yp).max()) * 1.1

            hb = ax.hexbin(ya, yp, gridsize=24, cmap=cmap, mincnt=1, alpha=0.85,
                           rasterized=True, extent=[-lim, lim, -lim, lim])
            ax.plot([-lim, lim], [-lim, lim], "--", color="#C0392B", lw=0.8)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")

            txt = f"RMSE={r['rmse']:.2f} K/mo\nR²={r['r2']:.2f}"
            ax.text(0.95, 0.05, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.0,
                    bbox=dict(facecolor="white", alpha=0.85, pad=2, edgecolor="#DDDDDD", linewidth=0.3))
            ax.text(0.05, 0.94, panel_letters[i * 3 + j], transform=ax.transAxes, ha="left", va="top",
                    fontsize=8.0, fontweight="bold", color="#111111")
            ax.set_title(f"{rlabels[i]} → {rlabels[j]}", fontsize=7, fontweight="bold", pad=10)
            ax.grid(True, alpha=0.2, linewidth=0.3)
            ax.tick_params(labelsize=6)
            if j == 0:
                ax.set_ylabel("Predicted", fontsize=6.5)
            if i == 2:
                ax.set_xlabel("Actual", fontsize=6.5)

    fig.text(0.48, 0.02, "Actual ∂T/∂t (K/month)", fontsize=8, ha="center", fontweight="bold")
    fig.text(0.02, 0.525, "Predicted ∂T/∂t (K/month)", fontsize=8, va="center", rotation=90, fontweight="bold")

    cbar_ax = fig.add_subplot(gs[:, 3])
    cb = fig.colorbar(hb, cax=cbar_ax)
    cb.set_label("Point count", fontsize=6.5, fontweight="bold")
    cb.ax.tick_params(labelsize=5.5)

    fig.savefig(FIGS_PATH / "fig4_cross_validation.png", dpi=600, facecolor="white", transparent=False)
    fig.savefig(FIGS_PATH / "fig4_cross_validation.pdf", facecolor="white", transparent=False)
    plt.close(fig)
    PILImage.open(FIGS_PATH / "fig4_cross_validation.png").convert("RGB").save(
        FIGS_PATH / "fig4_cross_validation.tiff", dpi=(600, 600), compression="tiff_lzw"
    )
    print("Saved fig4_cross_validation.{png,pdf,tiff}")


if __name__ == "__main__":
    main()
