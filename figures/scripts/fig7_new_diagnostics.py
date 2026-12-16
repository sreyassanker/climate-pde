#!/usr/bin/env python3
"""
Figure 7: Native 0.05° satellite and land-surface coupling diagnostics (4 panels).

Reads output/satellite_land_coupling.npz (src/discovery/satellite_land_coupling.py).
Palette: Earth / Remote-Sensing theme (deep forest teal, warm amber gold, mauve).

Outputs: figures/fig7_satellite_coupling.{png,pdf,tiff}
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from scipy.stats import norm

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"
matplotlib.rcParams["axes.linewidth"] = 0.65

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGS_PATH = PROJECT_ROOT / "figures"
OUT_PATH = PROJECT_ROOT / "output/satellite_land_coupling.npz"

TAU_INDEX = 1  # tau = 0.05

# Distinct Earth / Satellite palette (forest teal, sage, amber gold, mauve)
C_FOREST = "#1F5F5B"
C_SAGE = "#52A391"
C_GOLD = "#D99B26"
C_MAUVE = "#7A3E65"
C_CHAR = "#1E242B"


def stars(p):
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def style_ax(ax, keep_right=False):
    ax.spines["top"].set_visible(False)
    if not keep_right:
        ax.spines["right"].set_visible(False)
    for s in ax.spines.values():
        s.set_linewidth(0.65)
        s.set_color("#333333")
    ax.tick_params(labelsize=6.6, width=0.65, length=2.8, colors="#222222")
    ax.grid(True, axis="y", alpha=0.22, linewidth=0.45, color="#888888")
    ax.set_axisbelow(True)


def add_panel_tag(ax, letter, title):
    ax.text(-0.12, 1.06, letter, transform=ax.transAxes,
            fontsize=9.5, fontweight="bold", va="bottom", ha="left", color="#111111")
    ax.set_title(title, fontsize=7.5, pad=6, loc="left", fontweight="bold", color="#222222")


def main():
    d = np.load(OUT_PATH, allow_pickle=True)
    regimes = [str(r) for r in d["regime_names"]]
    tau = float(d["thresholds"][TAU_INDEX])
    x = np.arange(len(regimes))

    r2_sad = d["r2_test_sad"][:, TAU_INDEX]
    r2_modis = d["modis_moist_r2_test"][:, TAU_INDEX]
    r2_dlst = d["r2_test_dlst"][:, TAU_INDEX]
    r_ta = d["modis_terra_aqua_corr"]
    vif_sad = float(np.nanmax(d["vif_sad"]))
    vif_modis = float(np.nanmax(d["modis_moist_vif"]))

    sad_names = [str(n) for n in d["pred_names_sad"]]
    cosad = d["coef_sad"][:, TAU_INDEX, :]
    sesad = d["se_hac_sad"][:, TAU_INDEX, :]
    psad = d["p_hac_sad"][:, TAU_INDEX, :]
    comod = d["modis_moist_coef"][:, TAU_INDEX, :]
    mod_names = [str(n) for n in d["modis_moist_pred_names"]]
    moist = ["q", "precip", "precip_lag"]

    dl_names = [str(n) for n in d["pred_names_dlst"]]
    cdlst = d["coef_dlst"][:, TAU_INDEX, :]
    sedlst = d["se_hac_dlst"][:, TAU_INDEX, :]
    pdlst = d["p_hac_dlst"][:, TAU_INDEX, :]

    fig = plt.figure(figsize=(7.55, 5.45), facecolor="white")
    gs = fig.add_gridspec(
        2, 2, height_ratios=[1.0, 1.08], width_ratios=[1.0, 1.0],
        left=0.085, right=0.915, bottom=0.085, top=0.915,
        wspace=0.31, hspace=0.38,
    )

    # ------------------------------------------------------------------ (a)
    axa = fig.add_subplot(gs[0, 0])
    w = 0.34
    axa.vlines(x - w / 2, 0.0, r2_sad, color=C_FOREST, lw=1.7, alpha=0.65, zorder=3)
    axa.plot(x - w / 2, r2_sad, "o", ms=5.2, mfc=C_FOREST, mec="white", mew=0.65, zorder=5,
             label=rf"$\Delta T_{{\mathrm{{skin-air}}}}$ (Terra LST $-$ ERA5 $T_{{2m}}$; max VIF = {vif_sad:.2f})")
    axa.vlines(x + w / 2, 0.0, r2_modis, color=C_GOLD, lw=1.7, alpha=0.65, zorder=3)
    axa.plot(x + w / 2, r2_modis, "o", ms=5.2, mfc=C_GOLD, mec="white", mew=0.65, zorder=5,
             label=rf"MODIS Aqua DTR$_{{\mathrm{{myd}}}}$ (moisture-only; max VIF = {vif_modis:.2f})")
    for xi, v in zip(x - w / 2, r2_sad):
        txt = f"{v:.3f}".replace("-", "−")
        if v >= 0:
            axa.text(xi, v + 0.015, txt, ha="center", va="bottom",
                     fontsize=5.6, fontweight="bold", color=C_FOREST)
        else:
            axa.text(xi, v - 0.014, txt, ha="center", va="top",
                     fontsize=5.6, fontweight="bold", color=C_FOREST)
    for xi, v in zip(x + w / 2, r2_modis):
        axa.text(xi, v + 0.015, f"{v:.3f}", ha="center", va="bottom",
                 fontsize=5.6, fontweight="bold", color="#9C6B0E")
    axa.axhline(0.0, color="#333333", lw=0.65)
    axa.set_xlim(-0.55, 3.55)
    axa.set_xticks(x)
    axa.set_xticklabels(regimes, fontsize=6.6)
    axa.set_ylabel(r"Out-of-sample $R^2_{\mathrm{test}}$ (2020–2023)", fontsize=7.2)
    axa.set_ylim(-0.075, 0.45)
    axa.legend(fontsize=5.35, loc="upper right", frameon=False, handlelength=1.15)
    style_ax(axa)
    add_panel_tag(axa, "a", rf"Out-of-sample moisture coupling ($\tau={tau:.2f}$)")

    # ------------------------------------------------------------------ (b)
    axb = fig.add_subplot(gs[0, 1])
    axb.vlines(x, 0.0, r2_dlst, color=C_SAGE, lw=2.0, alpha=0.65, zorder=3)
    b_dots, = axb.plot(x, r2_dlst, "o", ms=5.6, mfc=C_SAGE, mec="white", mew=0.7, zorder=5,
                       label=r"$\partial(\mathrm{LST}'_{\mathrm{day}})/\partial t$ "
                             r"$R^2_{\mathrm{test}}$ (moisture-only)")
    for xi, v in zip(x, r2_dlst):
        axb.text(xi, v + 0.0042, f"{v:.3f}", ha="center", va="bottom",
                 fontsize=5.6, fontweight="bold", color="#296E5F")
    axb.set_ylabel(r"Out-of-sample $R^2_{\mathrm{test}}$ (2020–2023)", fontsize=7.2, color="#111111")
    axb.tick_params(axis="y", labelcolor="#222222")
    axb.set_xlim(-0.55, 3.55)
    axb.set_ylim(0, 0.092)
    axb.set_xticks(x)
    axb.set_xticklabels(regimes, fontsize=6.6)
    style_ax(axb, keep_right=True)
    add_panel_tag(axb, "b", r"$\partial(\mathrm{LST}'_{\mathrm{day}})/\partial t$ skill vs. inter-sensor DTR $r$")

    axb2 = axb.twinx()
    axb2.spines["top"].set_visible(False)
    axb2.spines["left"].set_visible(False)
    axb2.spines["right"].set_linewidth(0.75)
    axb2.spines["right"].set_color(C_MAUVE)
    l_ta = axb2.plot(x, r_ta, "o--", color=C_MAUVE, ms=4.2, lw=1.25,
                     mfc=C_MAUVE, mec="white", mew=0.6,
                     label=r"Terra–Aqua DTR agreement $r$", zorder=6)
    for xi, v in zip(x, r_ta):
        axb2.annotate(f"{v:.2f}", (xi, v), textcoords="offset points",
                      xytext=(0, 6), ha="center", va="bottom",
                      fontsize=5.6, fontweight="bold", color=C_MAUVE)
    axb2.set_ylim(0.0, 0.96)
    axb2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    axb2.set_ylabel(r"Terra–Aqua DTR agreement $r$", fontsize=7.2, color=C_MAUVE)
    axb2.tick_params(labelsize=6.6, colors=C_MAUVE, width=0.65, length=2.8)
    handles_b = [b_dots, l_ta[0]]
    labels_b = [b_dots.get_label(), l_ta[0].get_label()]
    axb.legend(handles_b, labels_b, fontsize=5.4, loc="upper left", frameon=False,
               handlelength=1.25)

    # ------------------------------------------------------------------ (c)
    axc = fig.add_subplot(gs[1, 0])
    bw = 0.22
    offs = [-bw, 0.0, bw]
    cols_c = [C_FOREST, C_SAGE, C_GOLD]
    labs_c = [
        r"$q$ ($\Delta T_{\mathrm{skin-air}}$)",
        r"$P_t$ ($\Delta T_{\mathrm{skin-air}}$)",
        r"$P_{t-1}$ ($\Delta T_{\mathrm{skin-air}}$)",
    ]
    dot_handles = []
    for k, term in enumerate(moist):
        j = sad_names.index(term)
        jm = mod_names.index(term)
        vals = cosad[:, j]
        d_vals = comod[:, jm]
        se = np.where(np.isfinite(sesad[:, j]), sesad[:, j], 0.0)
        err = 1.96 * se
        nz = np.isfinite(vals) & (vals != 0.0)
        if np.any(nz):
            axc.vlines((x + offs[k])[nz], 0.0, vals[nz], color=cols_c[k],
                       lw=1.25, alpha=0.45, zorder=2)
        eb = axc.errorbar(x + offs[k], vals, yerr=err, fmt="o", ms=4.3,
                          mfc=cols_c[k], mec="white", mew=0.55,
                          ecolor="#333333", elinewidth=0.7, capsize=1.5,
                          zorder=4, label=labs_c[k])
        dot_handles.append(eb)
        for xi, v, e, dv, p in zip(x + offs[k], vals, err, d_vals, psad[:, j]):
            if np.isfinite(v) and v != 0.0:
                tip = (v - e) if v < 0 else (v + e)
                if v < 0:
                    anchor_y = min(tip, dv) if (np.isfinite(dv) and dv < tip + 0.025) else tip
                    axc.annotate(stars(p), (xi, anchor_y), textcoords="offset points",
                                 xytext=(0, -3.5), ha="center", va="top",
                                 fontsize=5.6, fontweight="bold", color="#222222")
                else:
                    anchor_y = max(tip, dv) if (np.isfinite(dv) and dv > tip - 0.025) else tip
                    axc.annotate(stars(p), (xi, anchor_y), textcoords="offset points",
                                 xytext=(0, 3.2), ha="center", va="bottom",
                                 fontsize=5.6, fontweight="bold", color="#222222")
        axc.plot(x + offs[k], d_vals, "D", mfc=C_CHAR, mec="white",
                 mew=0.65, ms=3.2, zorder=6)
    diam_h, = axc.plot([], [], "D", mfc=C_CHAR, mec="white", mew=0.65, ms=3.2,
                       label=r"MODIS Aqua DTR$_{\mathrm{myd}}$ (no $T_{2m}$)")
    axc.axhline(0.0, color="#333333", lw=0.65)
    axc.set_xlim(-0.55, 3.55)
    axc.set_xticks(x)
    axc.set_xticklabels(regimes, fontsize=6.6)
    axc.set_ylabel("Standardized coefficient", fontsize=7.2)
    axc.set_xlabel("Climate regime", fontsize=7.2)
    axc.set_ylim(-0.62, 0.24)
    axc.legend(handles=dot_handles + [diam_h], fontsize=5.35, ncol=2, loc="upper right",
               frameon=False, handlelength=1.1, columnspacing=0.9)
    axc.text(0.02, 0.025, r"Driscoll–Kraay HAC: *$P < 0.05$, **$P < 0.01$, ***$P < 0.001$",
             transform=axc.transAxes, ha="left", va="bottom", fontsize=5.0, color="#555555")
    style_ax(axc)
    add_panel_tag(axc, "c", "Standardized moisture weights (HAC)")

    # ------------------------------------------------------------------ (d)
    axd = fig.add_subplot(gs[1, 1])
    terms_d = ["precip", "precip_lag"]
    cols_d = [C_FOREST, C_GOLD]
    labs_d = [r"$P_t$ (contemporaneous)", r"$P_{t-1}$ (1-month lag)"]
    offs_d = [-0.17, 0.17]
    for k, term in enumerate(terms_d):
        j = dl_names.index(term)
        vals = cdlst[:, j]
        se = np.where(np.isfinite(sedlst[:, j]), sedlst[:, j], 0.0)
        err = 1.96 * se
        nz = np.isfinite(vals) & (vals != 0.0)
        if np.any(nz):
            axd.vlines((x + offs_d[k])[nz], 0.0, vals[nz], color=cols_d[k],
                       lw=1.5, alpha=0.48, zorder=2)
        axd.errorbar(x + offs_d[k], vals, yerr=err, fmt="o", ms=5.0,
                     mfc=cols_d[k], mec="white", mew=0.65,
                     ecolor="#333333", elinewidth=0.75, capsize=1.6,
                     zorder=4, label=labs_d[k])
        for xi, v, e, p in zip(x + offs_d[k], vals, err, pdlst[:, j]):
            if np.isfinite(v) and v != 0.0:
                axd.text(xi, 0.018 if v < 0 else -0.018, f"{v:+.2f}",
                         ha="center", va="bottom" if v < 0 else "top",
                         fontsize=5.2, fontweight="bold", color=cols_d[k], zorder=6)
                cap_y = (v + e) if v >= 0 else (v - e)
                axd.annotate(stars(p), (xi, cap_y), textcoords="offset points",
                             xytext=(0, 2.5 if v >= 0 else -2.5), ha="center",
                             va="bottom" if v >= 0 else "top", fontsize=5.8,
                             fontweight="bold", color="#222222")
    axd.axhline(0.0, color="#333333", lw=0.65)
    axd.set_xlim(-0.55, 3.55)
    axd.set_xticks(x)
    axd.set_xticklabels(regimes, fontsize=6.6)
    axd.set_xlabel("Climate regime", fontsize=7.2)
    axd.set_ylabel(r"$\partial(\mathrm{LST}'_{\mathrm{day}})/\partial t$ coeff. ($\mathrm{month}^{-1}$)", fontsize=7.2)
    axd.set_ylim(-0.28, 0.34)
    axd.legend(fontsize=5.5, loc="upper left", ncol=2, frameon=False,
               handlelength=1.1, columnspacing=0.9)
    axd.text(0.98, 0.02, r"*$P < 0.05$, ***$P < 0.001$",
             transform=axd.transAxes, ha="right", va="bottom", fontsize=5.0, color="#555555")
    style_ax(axd)
    add_panel_tag(axd, "d", "Soil-moisture memory in LST tendency")

    out_png = FIGS_PATH / "fig7_satellite_coupling.png"
    out_pdf = FIGS_PATH / "fig7_satellite_coupling.pdf"
    out_tiff = FIGS_PATH / "fig7_satellite_coupling.tiff"
    fig.savefig(out_png, dpi=600, facecolor="white", transparent=False)
    fig.savefig(out_pdf, facecolor="white", transparent=False)
    img_pil = PILImage.open(out_png).convert("RGB")
    img_pil.save(out_png, dpi=(600, 600))
    img_pil.save(out_tiff, compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)
    print(f"Saved {out_png.name}, {out_pdf.name}, {out_tiff.name}")


if __name__ == "__main__":
    main()
