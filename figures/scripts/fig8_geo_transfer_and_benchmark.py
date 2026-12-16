#!/usr/bin/env python3
"""
Figure 8: Non-leaking geographic thermal-inertia transfer and full-domain
12-month forecast benchmark (6 panels: a–b LORO transfer, c–f per-regime skill).

Reads:
  output/geographic_transfer.npz   (src/discovery/geographic_transfer.py)
  output/full_domain_benchmark.npz (src/prediction/full_domain_benchmark.py)

Palette: Atmospheric / Dynamical Modeling theme (cobalt navy, coral terracotta,
cool slate silver), distinct from Figure 7.

Outputs: figures/fig8_geo_transfer_and_benchmark.{png,pdf,tiff}
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"
matplotlib.rcParams["axes.linewidth"] = 0.65

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGS_PATH = PROJECT_ROOT / "figures"
GEO_PATH = PROJECT_ROOT / "output/geographic_transfer.npz"
BENCH_PATH = PROJECT_ROOT / "output/full_domain_benchmark.npz"

# Distinct Atmospheric / Benchmark palette (coral terracotta, cobalt navy, pewter slate)
C_A = "#C85A4A"   # muted terracotta coral
C_B = "#2C5697"   # deep cobalt blue
C_C = "#A3ADB8"   # cool silver slate

MODEL_STYLE = {
    "sin": ("sin ODE", "#2C5697", "-", "o", 1.35, "#2C5697", "white", 0.45, 3),
    "sin_ty": (r"sin + $\partial T^*/\partial y$", "#5F94CC", "--", "s", 1.25, "white", "#4A7EB8", 0.9, 4),
    "auto_mv": (r"Auto MV ($T^*, q^*$)", "#6D8A2E", "-.", "^", 1.25, "#6D8A2E", "white", 0.45, 3.5),
    "ode2_ar1": ("ODE2 + AR(1)", "#7B5EA7", "-", "D", 1.35, "#7B5EA7", "white", 0.45, 3),
    "sarima_d1": (r"SARIMA(1,0,0)$\times$(0,1,1)$_{12}$", "#C85A4A", "-", "v", 1.35, "#C85A4A", "white", 0.45, 4),
    "clim_causal": ("Clim (causal)", "#1E242B", ":", "P", 1.45, "#1E242B", "white", 0.4, 5),
}


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for s in ax.spines.values():
        s.set_linewidth(0.65)
        s.set_color("#333333")
    ax.tick_params(labelsize=6.4, width=0.65, length=2.8, colors="#222222")
    ax.grid(True, axis="y", alpha=0.22, linewidth=0.45, color="#888888")
    ax.set_axisbelow(True)


def add_tag(ax, letter, title):
    ax.text(-0.13, 1.05, letter, transform=ax.transAxes,
            fontsize=9.5, fontweight="bold", va="bottom", ha="left", color="#111111")
    ax.set_title(title, fontsize=7.3, pad=5, loc="left", fontweight="bold", color="#222222")


def main():
    g = np.load(GEO_PATH, allow_pickle=True)
    b = np.load(BENCH_PATH, allow_pickle=True)
    regimes = [str(r) for r in g["regime_names"]]
    regimes_2line = [r.replace("/", "/\n") if "/" in r else r for r in regimes]
    x = np.arange(len(regimes))

    rmse = {
        "A": g["loro_rmse_A_sin"],
        "B": g["loro_rmse_B_ols_sin"],
        "C": g["loro_rmse_C_sin"],
    }
    amp = {
        "A": g["loro_amp_err_A_sin"],
        "B": g["loro_amp_err_B_ols_sin"],
        "C": g["loro_amp_err_C_sin"],
    }

    fig = plt.figure(figsize=(7.65, 5.45), facecolor="white")
    outer = fig.add_gridspec(
        1, 2, width_ratios=[1.02, 1.36],
        left=0.072, right=0.985, bottom=0.095, top=0.875, wspace=0.25,
    )
    gs_left = outer[0, 0].subgridspec(2, 1, hspace=0.40)
    gs_right = outer[0, 1].subgridspec(2, 2, hspace=0.34, wspace=0.22)

    # ------------------------------------------------------------------ (a) LORO RMSE
    axa = fig.add_subplot(gs_left[0, 0])
    w = 0.27
    axa.vlines(x - w, 0.0, rmse["A"], color=C_A, lw=1.45, alpha=0.55, zorder=2)
    axa.plot(x - w, rmse["A"], "o", ms=4.8, mfc=C_A, mec="white", mew=0.55, zorder=4,
             label=r"A: $\sigma_{\mathrm{train}}(\partial T/\partial t)$ (no geo)")
    axa.vlines(x, 0.0, rmse["B"], color=C_B, lw=1.45, alpha=0.55, zorder=2)
    axa.plot(x, rmse["B"], "s", ms=4.6, mfc=C_B, mec="white", mew=0.55, zorder=4,
             label=r"B: $\hat{\sigma}(\partial T/\partial t)$ (static geo OLS)")
    axa.vlines(x + w, 0.0, rmse["C"], color=C_C, lw=1.45, alpha=0.65, zorder=2)
    axa.plot(x + w, rmse["C"], "^", ms=4.9, mfc=C_C, mec="white", mew=0.55, zorder=4,
             label=r"C: $\sigma_{\mathrm{test}}(\partial T/\partial t)$ (leaky bound)")

    for idx in range(len(regimes)):
        va, vb, vc = rmse["A"][idx], rmse["B"][idx], rmse["C"][idx]
        axa.text(x[idx] - w - 0.02, va + 0.08, f"{va:.2f}", ha="center", va="bottom",
                 fontsize=4.7, fontweight="bold", color="#9E3B2E")
        dx_b = 0.04 if idx == 2 else 0.0
        axa.text(x[idx] + dx_b, vb + 0.08, f"{vb:.2f}", ha="center", va="bottom",
                 fontsize=4.7, fontweight="bold", color=C_B)
        axa.text(x[idx] + w + 0.02, vc + 0.08, f"{vc:.2f}", ha="center", va="bottom",
                 fontsize=4.7, fontweight="bold", color="#56616D")

    axa.annotate(
        f"Florida: {rmse['A'][2]:.2f} → {rmse['B'][2]:.2f} K/mo\n(−33% RMSE)",
        xy=(2.0, rmse["B"][2] + 0.27), xycoords="data",
        xytext=(0.03, 0.64), textcoords="axes fraction",
        fontsize=5.1, color=C_B, fontweight="bold", va="top", ha="left",
        arrowprops=dict(arrowstyle="->", lw=0.75, color=C_B, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_B, lw=0.45, alpha=0.96),
    )
    axa.set_xlim(-0.52, 3.52)
    axa.set_xticks(x)
    axa.set_xticklabels(regimes_2line, fontsize=6.0)
    axa.set_ylabel("LORO RMSE (K/month)", fontsize=7.0)
    axa.set_ylim(0, 3.05)
    axa.legend(fontsize=5.05, loc="upper left", frameon=False, handlelength=1.1)
    style_ax(axa)
    add_tag(axa, "a", "Geographic transfer RMSE")

    # ------------------------------------------------------------------ (b) Amplitude Bias
    axb = fig.add_subplot(gs_left[1, 0])
    axb.vlines(x - w, 0.0, amp["A"], color=C_A, lw=1.45, alpha=0.55, zorder=2)
    axb.plot(x - w, amp["A"], "o", ms=4.8, mfc=C_A, mec="white", mew=0.55, zorder=4)
    axb.vlines(x, 0.0, amp["B"], color=C_B, lw=1.45, alpha=0.55, zorder=2)
    axb.plot(x, amp["B"], "s", ms=4.6, mfc=C_B, mec="white", mew=0.55, zorder=4)
    axb.vlines(x + w, 0.0, amp["C"], color=C_C, lw=1.45, alpha=0.65, zorder=2)
    axb.plot(x + w, amp["C"], "^", ms=4.9, mfc=C_C, mec="white", mew=0.55, zorder=4)
    axb.axhline(0.0, color="#333333", lw=0.7, ls="--", alpha=0.75)

    for idx in range(len(regimes)):
        va, vb, vc = amp["A"][idx], amp["B"][idx], amp["C"][idx]
        dx_a = -0.04 if idx == 0 else 0.0
        dx_b = 0.05 if idx in (0, 2) else 0.0
        dx_c = 0.04 if idx in (0, 1) else 0.0
        axb.text(x[idx] - w + dx_a, va + (4.2 if va >= 0 else -4.5), f"{va:+.0f}%",
                 ha="center", va="bottom" if va >= 0 else "top",
                 fontsize=4.6, fontweight="bold", color="#9E3B2E")
        axb.text(x[idx] + dx_b, vb + (4.2 if vb >= 0 else -4.5), f"{vb:+.0f}%",
                 ha="center", va="bottom" if vb >= 0 else "top",
                 fontsize=4.6, fontweight="bold", color=C_B)
        axb.text(x[idx] + w + dx_c, vc + (4.2 if vc >= 0 else -4.5), f"{vc:+.0f}%",
                 ha="center", va="bottom" if vc >= 0 else "top",
                 fontsize=4.6, fontweight="bold", color="#56616D")
    axb.set_xlim(-0.52, 3.52)
    axb.set_xticks(x)
    axb.set_xticklabels(regimes_2line, fontsize=6.0)
    axb.set_ylabel("Amplitude error (%)", fontsize=7.0)
    axb.set_ylim(-25, 96)
    style_ax(axb)
    add_tag(axb, "b", "Seasonal amplitude bias")

    # ------------------------------------------------------------------ (c–f) 2x2 Regime Benchmark
    leads = np.asarray(b["leads"], dtype=int)
    xl = leads
    models = [str(m) for m in b["model_names"]]
    rmse_k = b["rmse_k"]
    n_cells = [int(n) for n in b["n_cells"]]
    panel_letters = ["c", "d", "e", "f"]

    legend_handles, legend_labels = None, None
    for ri in range(len(regimes)):
        axr = fig.add_subplot(gs_right[ri // 2, ri % 2])
        for m in models:
            if m not in MODEL_STYLE:
                continue
            lab, col, ls, mk, lw, mfc, mec, mew, zo = MODEL_STYLE[m]
            mi = models.index(m)
            axr.plot(xl, rmse_k[ri, mi, :], ls, color=col, marker=mk,
                     ms=3.2, lw=lw, mfc=mfc, mec=mec, mew=mew, zorder=zo, label=lab)
        axr.set_xlim(0.3, 12.7)
        axr.set_xticks(leads)
        axr.set_xticklabels([str(l) for l in leads], fontsize=6.4)
        axr.set_ylim(0.82, 3.25)
        axr.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0])
        if ri % 2 == 0:
            axr.set_ylabel("Per-pixel RMSE (K)", fontsize=7.0)
        else:
            axr.tick_params(labelleft=False)
        if ri // 2 == 1:
            axr.set_xlabel("Lead (months)", fontsize=7.0)
        else:
            axr.tick_params(labelbottom=False)
        style_ax(axr)
        add_tag(axr, panel_letters[ri], f"{regimes[ri]} ({n_cells[ri]} cells)")
        if legend_handles is None:
            legend_handles, legend_labels = axr.get_legend_handles_labels()

    fig.legend(
        legend_handles, legend_labels,
        loc="upper center", bbox_to_anchor=(0.685, 0.985),
        ncol=3, fontsize=5.8, frameon=False,
        handlelength=1.6, columnspacing=1.0, handletextpad=0.45,
    )

    out_png = FIGS_PATH / "fig8_geo_transfer_and_benchmark.png"
    out_pdf = FIGS_PATH / "fig8_geo_transfer_and_benchmark.pdf"
    out_tiff = FIGS_PATH / "fig8_geo_transfer_and_benchmark.tiff"
    fig.savefig(out_png, dpi=600, facecolor="white", transparent=False)
    fig.savefig(out_pdf, facecolor="white", transparent=False)
    img_pil = PILImage.open(out_png).convert("RGB")
    img_pil.save(out_png, dpi=(600, 600))
    img_pil.save(out_tiff, compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)
    print(f"Saved {out_png.name}, {out_pdf.name}, {out_tiff.name}")


if __name__ == "__main__":
    main()
