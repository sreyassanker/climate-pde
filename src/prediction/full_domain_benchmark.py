"""
Full-domain 12-month forward forecast benchmark on the 0.25° analysis grid.

The 0.25° fields are 5x5 block means of the 0.05° harmonized archive, which is
ERA5 bilinearly resampled onto a half-cell-offset 0.05° grid.  They are therefore
not native ERA5 0.25° values, and their cell centres sit 0.125° from the ERA5
0.25° nodes.

Scope
-----
All 1,456 terrestrial cells of data/climate_multivariate.nc, coarsened with
common.load_coarsened_025(), partitioned into the same four non-overlapping
regimes as src/discovery/geographic_transfer.py (West/Plains, Gulf/Central,
Florida, East/Carolinas).  No data file is modified.

Leakage controls
----------------
  * Every mean and standard deviation (per pixel) is fitted on 2000-2019
    (months 0..239) only.
  * Every model coefficient (ODE forcing, PDE, coupled system, 2-harmonic
    seasonal cycle, AR(1), SARIMA) is estimated on 2000-2019 only.
  * The SARIMA filter state and the climatology are updated with observations
    strictly older than the forecast start month (no future information).
  * 36 starts: Jan 2020 .. Dec 2022 (indices 240..275), 12-month forecasts,
    so every forecast target lies in 2020-2023.

Models
------
  sin           dT*/dt = a sin(2 pi t / 12), unconstrained, RK4 rollout.
  sin_ty        dT*/dt = a sin(2 pi t / 12) + b dT*/dy, forced 2-term PDE.
  auto_mv       autonomous coupled (T*, q*): dT*/dt and dq*/dt are discovered
                by STLSQ on [sin, cos, T*, q*, dT*/dy, T* q*]; both fields are
                rolled out together, so no observed future q* is used.
  ode2_ar1      2-harmonic seasonal cycle + per-pixel causal AR(1) on the
                seasonal anomalies: T^ = h(t) + phi^lead * r(start), with h the
                least-squares [1, sin, cos, sin2, cos2] fit and phi the lag-1
                autocorrelation of r = T* - h over 2000-2019.
  sarima_d1     SARIMA(1,0,0)x(0,1,1)_12 per pixel, fitted on 2000-2019 only:
                  (1 - phi B)(1 - B^12) T*(t) = c + (1 + Theta B^12) e(t)
                Theta is chosen on a grid over [-0.95, 0] by one-step-ahead
                SSE, phi and c are re-estimated by OLS given Theta, and phi is
                clipped to |phi| <= 0.95.  The innovation filter is run
                causally up to the start month, so no month >= start is read.
                Future innovations in the forecast are set to zero.
  persist       T^(start + lead) = T*(start).
  clim_causal   per-pixel month-of-year mean of T* over months strictly before
                the start month.

Meridional derivative
---------------------
dT*/dy is taken along each grid column among LAND cells only, using the nearest
land cell above and below (central in index space, correct for the non-uniform
gap).  Ocean cells never enter the stencil, so no fill value is used.  At the
ends of a column (the closed northern edge of the domain, and cells that have
no land neighbour on one side) the gradient is set to zero: one-sided end
differences were tested and give an exponentially growing boundary mode of the
b dT/dy operator (spectral radius 1.077 per 0.1-month RK4 step, ~7e3 over 12
months), so the neutral, flux-free end condition is used instead.

Run:
    python src/prediction/full_domain_benchmark.py
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "discovery"))
warnings.filterwarnings("ignore")

from common import (  # noqa: E402
    DATA_PATH,
    land_derivative_stencil,
    load_coarsened_025,
    make_land_ddy,
    stlsq,
)
from geographic_transfer import REGIME_KEYS, REGIMES, regime_columns  # noqa: E402

OUT_PATH = PROJECT_ROOT / "output/full_domain_benchmark.npz"

N_TRAIN = 240            # 2000-2019
STARTS = list(range(240, 276))   # Jan 2020 .. Dec 2022
N_STEPS = 12
LEADS = [1, 3, 6, 12]
DY = 0.25
N_SUB = 10               # RK4 sub-steps per month

MODELS = ["sin", "sin_ty", "auto_mv", "ode2_ar1", "sarima_d1", "persist", "clim_causal"]
LABELS = {
    "sin": "sin ODE",
    "sin_ty": "sin + dT/dy",
    "auto_mv": "Auto MV (T*,q*)",
    "ode2_ar1": "ODE2 + AR(1)",
    "sarima_d1": "SARIMA (D=1)",
    "persist": "Persistence",
    "clim_causal": "Clim (causal)",
}


# --------------------------------------------------------------------------- #
# meridional derivative on land cells only (shared helper in common.py)
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# RK4 steps (same integrator as src/prediction/arima_baseline.py)
# --------------------------------------------------------------------------- #
def rk4_1d(T, t_val, dt_sub, rhs):
    k1 = rhs(T, t_val)
    k2 = rhs(T + 0.5 * dt_sub * k1, t_val + 0.5 * dt_sub)
    k3 = rhs(T + 0.5 * dt_sub * k2, t_val + 0.5 * dt_sub)
    k4 = rhs(T + dt_sub * k3, t_val + dt_sub)
    return T + (dt_sub / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rk4_coupled(T, q, t_val, dt_sub, rhs):
    k1T, k1q = rhs(T, q, t_val)
    k2T, k2q = rhs(T + 0.5 * dt_sub * k1T, q + 0.5 * dt_sub * k1q, t_val + 0.5 * dt_sub)
    k3T, k3q = rhs(T + 0.5 * dt_sub * k2T, q + 0.5 * dt_sub * k2q, t_val + 0.5 * dt_sub)
    k4T, k4q = rhs(T + dt_sub * k3T, q + dt_sub * k3q, t_val + dt_sub)
    return (
        T + (dt_sub / 6.0) * (k1T + 2.0 * k2T + 2.0 * k3T + k4T),
        q + (dt_sub / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q),
    )


# --------------------------------------------------------------------------- #
# SARIMA (D = 1) per pixel, vectorized Hannan-Rissanen ARMA
# --------------------------------------------------------------------------- #
PHIS = np.linspace(0.0, 0.95, 20)
THETAS = np.linspace(-0.95, 0.0, 20)


def _innovations(w, c, phi, theta, t_from, t_to, e_init=None):
    """Causal one-step-ahead innovations of (1-phi B)(1-B^12)Y = c + (1+Theta B^12)e.

    theta may be a scalar or a per-pixel vector.  Returns e with zeros outside
    [max(t_from, 12), t_to].
    """
    e = np.zeros_like(w)
    if e_init is not None:
        e[:t_from] = e_init
    for t in range(max(t_from, 12), t_to + 1):
        prev = e[t - 12]
        e[t] = w[t] - c - phi * w[t - 1] - theta * prev
    return e


def fit_sarima_per_pixel(Y, n_train, s=12, phis=PHIS, thetas=THETAS, filter_to=None):
    """SARIMA(1,0,0)x(0,1,1)_12 fitted per pixel on rows 0..n_train-1.

    phi and Theta are chosen jointly on a grid over phi in [0, 0.95] and Theta
    in [-0.95, 0], minimising the one-step-ahead SSE of the training window
    (rows 2s .. n_train-1, which drops the filter start-up).  c is the mean
    year-on-year difference.  The innovation history is then filtered causally
    through `filter_to` (default n_train-1) with the chosen coefficients.
    """
    nt, nc = Y.shape
    w = np.full_like(Y, np.nan)
    w[s:] = Y[s:] - Y[:-s]
    rows = np.arange(s + 1, n_train)
    c = np.linalg.lstsq(np.ones((rows.size, 1)), w[rows], rcond=None)[0][0]

    score_rows = np.arange(min(2 * s, n_train - 1), n_train)
    best = np.full(nc, np.inf)
    bphi = np.full(nc, phis[0])
    bth = np.full(nc, thetas[-1])
    for ph in phis:
        for th in thetas:
            e = _innovations(w, c, ph, th, s + 1, n_train - 1)
            sse = np.sum(e[score_rows] ** 2, axis=0)
            m = sse < best
            best[m] = sse[m]
            bphi[m] = ph
            bth[m] = th

    t_end = n_train - 1 if filter_to is None else filter_to
    e_hist = _innovations(w, c, bphi, bth, s + 1, t_end)
    return dict(c=c, phi=bphi, theta=bth, s=s, e=e_hist, w=w,
                theta_median=float(np.median(bth)), phi_median=float(np.median(bphi)))


def sarima_forecast(fit, Y, start, n_steps):
    """Causal forecast; innovations after `start` are set to zero."""
    c, phi, th, s, e = fit["c"], fit["phi"], fit["theta"], fit["s"], fit["e"]
    w_prev = Y[start] - Y[start - s]
    out = np.empty((n_steps, Y.shape[1]))
    for h in range(1, n_steps + 1):
        t = start + h
        w_hat = c + phi * w_prev + th * e[t - s]
        out[h - 1] = Y[t - s] + w_hat
        w_prev = w_hat
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    t_start_wall = time.time()
    np.set_printoptions(suppress=True)

    ds = load_coarsened_025(DATA_PATH)
    lat = ds["lat"].values.astype(np.float64)
    lon = ds["lon"].values.astype(np.float64)
    land_mask = np.asarray(ds["land_mask"].values, dtype=bool)
    t2m = np.asarray(ds["t2m"].values, dtype=np.float64)
    q = np.asarray(ds["q"].values, dtype=np.float64)
    ds.close()

    nt, ny, nx = t2m.shape
    n_land = int(land_mask.sum())
    print("=" * 100)
    print("FULL-DOMAIN 12-MONTH FORECAST BENCHMARK (0.25 deg, all land cells, 4 regimes)")
    print("=" * 100)
    print(f"grid {nt} months x {ny} lat x {nx} lon | land cells {n_land:,} | "
          f"train months 0..{N_TRAIN - 1} (2000-2019) | starts {STARTS[0]}..{STARTS[-1]} "
          f"(36 monthly, 2020-2022), leads 1..{N_STEPS}")

    cols, n_reassigned = regime_columns(land_mask, lat, lon)
    print("\nRegime partition (disjoint, covers every land cell):")
    for k in REGIME_KEYS:
        print(f"  {REGIMES[k]['label']:<15s} {cols[k].size:>6,d} cells")
    print(f"  {n_reassigned:,d} cells outside the four literal rectangles assigned "
          "to the nearest regime")

    # ---- land arrays ----
    T_land = t2m[:, land_mask]
    q_land = q[:, land_mask]
    n_nan = int(np.isnan(T_land).sum() + np.isnan(q_land).sum())
    if n_nan:
        print(f"\n  NOTE: {n_nan:,d} NaN values on land cells -> time nearest fill")
        for arr in (T_land, q_land):
            bad = np.flatnonzero(~np.isfinite(arr).all(axis=0))
            for c in bad:
                v = arr[:, c]
                ok = np.isfinite(v)
                if ok.any():
                    v[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), v[ok])
                else:
                    v[:] = 0.0
    else:
        print("\n  No NaN values on land cells (ocean cells are never used).")

    mu = T_land[:N_TRAIN].mean(axis=0)
    sd = T_land[:N_TRAIN].std(axis=0)
    sd[sd < 1e-8] = 1.0
    q_mu = q_land[:N_TRAIN].mean(axis=0)
    q_sd = q_land[:N_TRAIN].std(axis=0)
    q_sd[q_sd < 1e-12] = 1.0

    Tn_land = (T_land - mu) / sd
    qn_land = (q_land - q_mu) / q_sd
    print(f"  Per-pixel training stats: t2m mean {mu.mean():.2f} K, sd {sd.mean():.3f} K | "
          f"q mean {q_mu.mean():.5f}, sd {q_sd.mean():.5f}")

    # normalized full-grid fields for the rollouts (ocean -> 0, never stencilled)
    mu_g = np.zeros((ny, nx))
    sd_g = np.ones((ny, nx))
    mu_g[land_mask] = mu
    sd_g[land_mask] = sd
    qmg = np.zeros((ny, nx))
    qsg = np.ones((ny, nx))
    qmg[land_mask] = q_mu
    qsg[land_mask] = q_sd
    with np.errstate(invalid="ignore"):
        Tn_grid = np.where(land_mask, (t2m - mu_g) / sd_g, 0.0)
        qn_grid = np.where(land_mask, (q - qmg) / qsg, 0.0)

    # ---- derivatives on the full grid ----
    A, B, den = land_derivative_stencil(land_mask, dy=DY)
    ddy_grid = make_land_ddy(A, B, den)
    dTy_land = np.empty_like(T_land)
    for t in range(nt):
        dTy_land[t] = ddy_grid(Tn_grid[t])[land_mask]

    dTdt_land = np.full_like(Tn_land, np.nan)
    dTdt_land[1:-1] = (Tn_land[2:] - Tn_land[:-2]) / 2.0
    dqdt_land = np.full_like(qn_land, np.nan)
    dqdt_land[1:-1] = (qn_land[2:] - qn_land[:-2]) / 2.0
    print(f"  dT*/dy on land-only stencils: mean |dT*/dy| {np.abs(dTy_land).mean():.4f} "
          "(standardized K per deg lat)")

    print("  SARIMA baseline: per-pixel SARIMA(1,0,0)x(0,1,1)_12, phi and Theta chosen "
          "jointly on the 2000-2019 one-step-ahead SSE")

    sin_1d = np.sin(2.0 * np.pi * np.arange(nt) / 12.0)
    cos_1d = np.cos(2.0 * np.pi * np.arange(nt) / 12.0)
    sin2_1d = np.sin(4.0 * np.pi * np.arange(nt) / 12.0)
    cos2_1d = np.cos(4.0 * np.pi * np.arange(nt) / 12.0)

    # harmonic design for ODE2, fitted on 2000-2019 only
    H_tr = np.column_stack([np.ones(N_TRAIN), sin_1d[:N_TRAIN], cos_1d[:N_TRAIN],
                            sin2_1d[:N_TRAIN], cos2_1d[:N_TRAIN]])

    rmse_sigma = np.zeros((len(REGIME_KEYS), len(MODELS), len(LEADS)))
    rmse_k = np.zeros_like(rmse_sigma)
    field_mean_err_rms_k = np.zeros_like(rmse_sigma)
    rmse_cell_lead12 = np.zeros((len(REGIME_KEYS), len(MODELS), n_land))
    coef_rows = []
    diag_rows = []

    for ri, key in enumerate(REGIME_KEYS):
        lcols = cols[key]
        ncell = lcols.size
        label = REGIMES[key]["label"]
        Y = Tn_land[:, lcols]
        Q = qn_land[:, lcols]

        # ---- coefficient fits on 2000-2019, regime cells only ----
        rows = np.arange(1, N_TRAIN - 1)
        S1 = sin_1d[rows]
        dT = dTdt_land[np.ix_(rows, lcols)]
        dQ = dqdt_land[np.ix_(rows, lcols)]
        Ty = dTy_land[np.ix_(rows, lcols)]
        Tt = Y[rows]
        Qt = Q[rows]

        a_sin = float(np.linalg.lstsq(np.repeat(S1, ncell)[:, None], dT.ravel(),
                                      rcond=None)[0][0])
        a_ty, b_ty = [float(v) for v in np.linalg.lstsq(
            np.column_stack([np.repeat(S1, ncell), Ty.ravel()]),
            dT.ravel(), rcond=None)[0]]

        names = ["sin", "cos", "T", "q", "T_y", "T*q"]
        Xm = np.column_stack([
            np.repeat(S1, ncell), np.repeat(cos_1d[rows], ncell),
            Tt.ravel(), Qt.ravel(), Ty.ravel(), (Tt * Qt).ravel(),
        ])
        cT = stlsq(Xm, dT.ravel(), thresholds=(0.1, 0.05, 0.02), min_support=1)
        cQ = stlsq(Xm, dQ.ravel(), thresholds=(0.1, 0.05, 0.02), min_support=1)
        dT_c = {n: float(cT[i]) for i, n in enumerate(names) if abs(cT[i]) > 1e-10}
        dQ_c = {n: float(cQ[i]) for i, n in enumerate(names) if abs(cQ[i]) > 1e-10}

        # ---- ODE2 + AR(1) ----
        Hc = np.linalg.lstsq(H_tr, Y[:N_TRAIN], rcond=None)[0]      # (5, ncell)
        resid = Y[:N_TRAIN] - H_tr @ Hc
        phi = (resid[1:] * resid[:-1]).sum(axis=0) / np.maximum(
            (resid[:-1] ** 2).sum(axis=0), 1e-12)
        phi = np.clip(phi, -0.999, 0.999)

        # ---- SARIMA per pixel (AR(1) on year-on-year differences) ----
        sar = fit_sarima_per_pixel(Y, N_TRAIN, filter_to=STARTS[-1])

        # ---- causal climatology accumulators ----
        csum = np.zeros((nt + 1, 12, ncell))
        ccnt = np.zeros((nt + 1, 12, ncell))
        for t in range(nt):
            csum[t + 1] = csum[t]
            ccnt[t + 1] = ccnt[t]
            csum[t + 1, t % 12] += Y[t]
            ccnt[t + 1, t % 12] += 1

        # ---- RK4 right-hand sides ----
        rhs_sin = lambda F, tv: a_sin * np.sin(2.0 * np.pi * tv / 12.0)
        rhs_ty = lambda F, tv: (a_ty * np.sin(2.0 * np.pi * tv / 12.0)
                                + b_ty * ddy_grid(F))

        def rhs_mv(Tf, qf, tv):
            sv = np.sin(2.0 * np.pi * tv / 12.0)
            cv = np.cos(2.0 * np.pi * tv / 12.0)
            ty = ddy_grid(Tf)
            feats = {"sin": sv, "cos": cv, "T": Tf, "q": qf, "T_y": ty, "T*q": Tf * qf}
            rT = sum(c * feats[k] for k, c in dT_c.items())
            rQ = sum(c * feats[k] for k, c in dQ_c.items()) if dQ_c else np.zeros_like(qf)
            return rT, rQ

        sq = {m: np.zeros(len(LEADS)) for m in MODELS}
        cnt = {m: np.zeros(len(LEADS), dtype=np.int64) for m in MODELS}
        sq_k = {m: np.zeros(len(LEADS)) for m in MODELS}
        sqm = {m: np.zeros(len(LEADS)) for m in MODELS}
        cntm = {m: np.zeros(len(LEADS), dtype=np.int64) for m in MODELS}
        per_cell_12 = {m: np.zeros(ncell) for m in MODELS}
        amax = {m: 0.0 for m in MODELS}

        dt_sub = 1.0 / N_SUB
        for s in STARTS:
            sar_fc = sarima_forecast(sar, Y, s, N_STEPS)
            base = Hc
            r0 = Y[s] - base[0] - (base[1] * sin_1d[s] + base[2] * cos_1d[s]
                                   + base[3] * sin2_1d[s] + base[4] * cos2_1d[s])
            clim_hist = csum[s] / np.maximum(ccnt[s], 1.0)

            T_s = Tn_grid[s].copy()
            T_p = Tn_grid[s].copy()
            T_m = Tn_grid[s].copy()
            q_m = qn_grid[s].copy()

            for step in range(1, N_STEPS + 1):
                tm = s + step - 1
                for sub in range(N_SUB):
                    tv = tm + sub * dt_sub
                    T_s = rk4_1d(T_s, tv, dt_sub, rhs_sin)
                    T_p = rk4_1d(T_p, tv, dt_sub, rhs_ty)
                    T_m, q_m = rk4_coupled(T_m, q_m, tv, dt_sub, rhs_mv)

                if step not in LEADS:
                    continue
                li = LEADS.index(step)
                tgt = s + step
                actual = Y[tgt]
                sv, cv = sin_1d[tgt], cos_1d[tgt]
                s2, c2 = sin2_1d[tgt], cos2_1d[tgt]
                harm = (Hc[0] + Hc[1] * sv + Hc[2] * cv + Hc[3] * s2 + Hc[4] * c2)

                preds = {
                    "sin": T_s[land_mask][lcols],
                    "sin_ty": T_p[land_mask][lcols],
                    "auto_mv": T_m[land_mask][lcols],
                    "ode2_ar1": harm + (phi ** step) * r0,
                    "sarima_d1": sar_fc[step - 1],
                    "persist": Y[s],
                    "clim_causal": clim_hist[tgt % 12],
                }
                for m in MODELS:
                    e = preds[m] - actual
                    sq[m][li] += float(np.sum(e ** 2))
                    sq_k[m][li] += float(np.sum((sd[lcols] * e) ** 2))
                    cnt[m][li] += ncell
                    # RMSE of the regime-mean field, genuinely in kelvin
                    sqm[m][li] += float((sd[lcols] * (preds[m] - actual)).mean() ** 2)
                    cntm[m][li] += 1
                    amax[m] = max(amax[m], float(np.max(np.abs(preds[m]))))
                    if step == 12:
                        per_cell_12[m] += e ** 2

        for mi, m in enumerate(MODELS):
            rmse_sigma[ri, mi] = np.sqrt(sq[m] / cnt[m])
            rmse_k[ri, mi] = np.sqrt(sq_k[m] / cnt[m])
            field_mean_err_rms_k[ri, mi] = np.sqrt(sqm[m] / cntm[m])
            rmse_cell_lead12[ri, mi, lcols] = np.sqrt(per_cell_12[m] / len(STARTS))

        coef_rows.append(dict(
            regime=key, a_sin=a_sin, a_ty=a_ty, b_ty=b_ty,
            dT_c=dT_c, dQ_c=dQ_c, phi_med=float(np.median(phi)),
            phi_min=float(phi.min()), phi_max=float(phi.max()),
        ))
        diag_rows.append(dict(regime=key, ncell=int(ncell),
                              sd_mean=float(sd[lcols].mean()),
                              dTy_mean=float(np.abs(dTy_land[:, lcols]).mean())))

        print(f"\n{'-' * 100}")
        print(f"{label}  ({ncell:,} cells)")
        print(f"  sin ODE: a = {a_sin:+.4f} | forced PDE: a = {a_ty:+.4f}, "
              f"b(dT/dy) = {b_ty:+.4f}")
        print(f"  Auto MV dT*/dt: { {k: round(v, 4) for k, v in dT_c.items()} }")
        print(f"  Auto MV dq*/dt: { {k: round(v, 4) for k, v in dQ_c.items()} }")
        print(f"  SARIMA(1,0,0)(0,1,1)_12: phi median {sar['phi_median']:.3f} "
              f"(range {sar['phi'].min():.3f}..{sar['phi'].max():.3f}), "
              f"Theta median {sar['theta_median']:.3f} "
              f"(range {sar['theta'].min():.3f}..{sar['theta'].max():.3f})")
        print(f"  ODE2+AR(1): phi median {np.median(phi):.3f} "
              f"(range {phi.min():.3f}..{phi.max():.3f}), "
              f"harmonic amp1 {(np.hypot(Hc[1], Hc[2])).mean():.3f}, "
              f"amp2 {(np.hypot(Hc[3], Hc[4])).mean():.3f}")
        print(f"  {'model':<20s}" + "".join(f"{'L' + str(l) + ' [K]':>12s}" for l in LEADS)
              + "  " + "".join(f"{'L' + str(l) + ' [sig]':>12s}" for l in LEADS))
        for mi, m in enumerate(MODELS):
            print(f"  {LABELS[m]:<20s}"
                  + "".join(f"{rmse_k[ri, mi, li]:>12.4f}" for li in range(len(LEADS)))
                  + "  "
                  + "".join(f"{rmse_sigma[ri, mi, li]:>12.4f}" for li in range(len(LEADS))))
        print("  Field-mean bias magnitude [K] = RMS over starts of |mean(sd * error)|"
              " over the regime cells (kelvin, not sigma units):")
        print(f"  {'model':<20s}" + "".join(f"{'L' + str(l):>12s}" for l in LEADS)
              + f"{'max|pred| [sig]':>18s}")
        for mi, m in enumerate(MODELS):
            print(f"  {LABELS[m]:<20s}"
                  + "".join(f"{field_mean_err_rms_k[ri, mi, li]:>12.4f}" for li in range(len(LEADS)))
                  + f"{amax[m]:>18.2f}")

    # ---- cross-regime summary ----
    print(f"\n{'=' * 100}")
    print("SUMMARY: RMSE [K] at lead 12, per regime")
    print(f"{'model':<20s}" + "".join(f"{REGIMES[k]['label'][:14]:>16s}" for k in REGIME_KEYS))
    for mi, m in enumerate(MODELS):
        print(f"{LABELS[m]:<20s}"
              + "".join(f"{rmse_k[ri, mi, 3]:>16.4f}" for ri in range(len(REGIME_KEYS))))
    print(f"\nMeans over the four regimes (K):")
    print(f"{'model':<20s}" + "".join(f"{'L' + str(l):>10s}" for l in LEADS))
    for mi, m in enumerate(MODELS):
        print(f"{LABELS[m]:<20s}"
              + "".join(f"{rmse_k[:, mi, li].mean():>10.4f}" for li in range(len(LEADS))))

    # ---- save ----
    out = dict(
        model_names=np.array(MODELS),
        model_labels=np.array([LABELS[m] for m in MODELS]),
        regime_keys=np.array(REGIME_KEYS),
        regime_names=np.array([REGIMES[k]["label"] for k in REGIME_KEYS]),
        leads=np.array(LEADS),
        starts=np.array(STARTS),
        n_train=np.array(N_TRAIN),
        n_steps=np.array(N_STEPS),
        n_sub=np.array(N_SUB),
        lat=lat, lon=lon, land_mask=land_mask,
        n_land=np.array(n_land),
        n_cells=np.array([cols[k].size for k in REGIME_KEYS]),
        rmse_sigma=rmse_sigma,
        rmse_k=rmse_k,
        field_mean_err_rms_k=field_mean_err_rms_k,
        rmse_cell_lead12=rmse_cell_lead12,
        a_sin=np.array([c["a_sin"] for c in coef_rows]),
        a_ty=np.array([c["a_ty"] for c in coef_rows]),
        b_ty=np.array([c["b_ty"] for c in coef_rows]),
        phi_median=np.array([c["phi_med"] for c in coef_rows]),
        sarima_spec=np.array("SARIMA(1,0,0)(0,1,1)_12 on standardized anomalies; phi clipped 0.95"),
        sigma_k=np.array([d["sd_mean"] for d in diag_rows]),
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_PATH, **out)
    print(f"\nSaved {len(out)} arrays to {OUT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Elapsed {time.time() - t_start_wall:.1f} s. "
          "No input data files were modified.")


if __name__ == "__main__":
    main()
