"""
Statistical inference & temporal autocorrelation audit on 0.25° block-averaged ERA5.

Evaluates:
1. Month-clustered standard errors (286 month-level clusters).
2. Driscoll-Kraay (1998) Heteroskedasticity and Autocorrelation Consistent (HAC)
   panel standard errors across Bartlett lag windows L in {1, 2, 3, 6, 12}.
3. Residual autocorrelation and effective sample size Neff.
"""

import sys
from pathlib import Path
import numpy as np
import scipy.stats as stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common import (
    DATA_PATH,
    DX_NATIVE,
    PATCH_SIZE_025,
    REGIONS,
    deriv_y_3d,
    extract_patch,
    load_coarsened_025,
)


def fmt_p(p):
    """Format a p-value without floating-point underflow to 0.0 (I-09)."""
    if not np.isfinite(p):
        return "nan"
    if p < 1e-16:
        return "<1e-16"
    return f"{p:.2e}"


def corr(x, y):
    """Pearson r, safe for a constant input."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.std() < 1e-12 or y.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def compute_driscoll_kraay(X, y, lags=(1, 2, 3, 6, 12), n_t=286, n_space=16):
    """Compute Driscoll-Kraay (1998) panel HAC standard errors with Bartlett kernel."""
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    X_panel = X.reshape(n_t, n_space, X.shape[1])
    e_panel = e.reshape(n_t, n_space)

    h_t = np.sum(X_panel * e_panel[:, :, None], axis=1)
    XtX_inv = np.linalg.inv(X.T @ X)

    dk_results = {}
    for L in lags:
        S = h_t.T @ h_t
        for lag in range(1, L + 1):
            w = 1.0 - lag / (L + 1.0)
            gamma_l = h_t[lag:].T @ h_t[:-lag]
            S += w * (gamma_l + gamma_l.T)
        V = XtX_inv @ S @ XtX_inv
        se = np.sqrt(np.diag(V))
        t_stat = beta / se
        # Two-sided p from the t distribution with (n_clusters - 1) df.  The
        # normal form 1 - cdf underflows to 0.0 for large |t| (I-09).
        p_vals = 2.0 * stats.t.sf(np.abs(t_stat), df=n_t - 1)
        dk_results[L] = {"beta": beta, "se": se, "t_stat": t_stat, "p_vals": p_vals}
    return beta, dk_results


def run_statistical_inference():
    print("=" * 78)
    print("STATISTICAL INFERENCE & PANEL AUTOCORRELATION AUDIT "
          "(0.25° BLOCK-AVERAGED SCALE, 5x5 MEAN OF THE 0.05° ARCHIVE)")
    print("=" * 78)

    ds = load_coarsened_025(DATA_PATH)
    for rk in ["carolinas", "ga_al", "florida"]:
        rlabel = REGIONS[rk]["label"]
        print(f"\n{'='*30} {rlabel.upper()} {'='*30}")
        patch = extract_patch(ds, rk, patch_size=PATCH_SIZE_025)
        arr_raw = patch["t2m"].values.astype(np.float64)
        arr = (arr_raw - arr_raw.mean()) / arr_raw.std()
        nt, ny, nx = arr.shape

        T_sp = arr.mean(axis=(1, 2))
        r1_raw = float(np.corrcoef(T_sp[:-1], T_sp[1:])[0, 1])
        neff_raw = nt * (1.0 - r1_raw) / (1.0 + r1_raw)
        print(f"[1] Raw spatial-mean T: lag-1 r1 = {r1_raw:.4f} -> Neff = {neff_raw:.1f} months (N={nt})")

        sin_t = np.sin(2.0 * np.pi * np.arange(nt) / 12.0)
        sin_3d = sin_t[:, None, None] * np.ones((1, ny, nx))
        Ty_3d = deriv_y_3d(arr, dx=DX_NATIVE, boundary="zero")
        dT = np.zeros_like(arr)
        dT[1:-1] = (arr[2:] - arr[:-2]) / 2.0

        valid = np.zeros_like(arr, dtype=bool)
        valid[1:-1, 1:-1, 1:-1] = True

        y = dT[valid]
        X = np.column_stack([sin_3d[valid], Ty_3d[valid]])
        n_obs = len(y)
        n_clusters = nt - 2
        n_space = (ny - 2) * (nx - 2)

        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        e = y - X @ beta
        N, K = X.shape
        XtX_inv = np.linalg.inv(X.T @ X)

        s2 = np.sum(e**2) / (N - K)
        se_naive = np.sqrt(np.diag(s2 * XtX_inv))
        t_naive = beta / se_naive
        p_naive = 2.0 * stats.t.sf(np.abs(t_naive), df=N - K)

        Xe_panel = (X * e[:, None]).reshape(n_clusters, n_space, K)
        ug = np.sum(Xe_panel, axis=1)
        dfc = ((N - 1) / (N - K)) * (n_clusters / (n_clusters - 1))
        V_clust = XtX_inv @ (ug.T @ ug) @ XtX_inv * dfc
        se_clust = np.sqrt(np.diag(V_clust))
        t_clust = beta / se_clust
        p_clust = 2.0 * stats.t.sf(np.abs(t_clust), df=n_clusters - 1)

        print(f"[2] Space-Time Regression ({n_obs:,} interior obs across {n_clusters} monthly clusters):")
        for idx, name in enumerate(["sin(2πt/12)", "∂T/∂y"]):
            print(f"    Naive OLS       {name:<12s}: coef={beta[idx]:+.4f}, se={se_naive[idx]:.6f}, t={t_naive[idx]:7.2f}, p={fmt_p(p_naive[idx])}")
            print(f"    Month-Clustered {name:<12s}: coef={beta[idx]:+.4f}, se={se_clust[idx]:.6f}, t={t_clust[idx]:7.2f}, p={fmt_p(p_clust[idx])}")

        resid_3d = np.zeros_like(arr)
        resid_3d[valid] = e
        resid_sp = resid_3d[:, 1:-1, 1:-1].mean(axis=(1, 2))[1:-1]
        r1_res = float(np.corrcoef(resid_sp[:-1], resid_sp[1:])[0, 1])
        r2_res = float(np.corrcoef(resid_sp[:-2], resid_sp[2:])[0, 1])
        neff_res = (nt - 2) * (1.0 - r1_res) / (1.0 + r1_res)
        print(f"[3] Residual lag-1 r1 = {r1_res:.4f} -> Neff = {neff_res:.1f} months | lag-2 r2 = {r2_res:.4f}")

        _, dk_res = compute_driscoll_kraay(X, y, lags=(1, 2, 3, 6, 12), n_t=n_clusters, n_space=n_space)
        print("[4] Driscoll-Kraay Panel HAC Standard Errors:")
        for L, rd in dk_res.items():
            print(f"    L={L:<2d}: sin t={rd['t_stat'][0]:6.2f} (p={fmt_p(rd['p_vals'][0])}) | "
                  f"∂T/∂y t={rd['t_stat'][1]:5.2f} (p={fmt_p(rd['p_vals'][1])})")

        # U-04: the manuscript's r(dT*/dy, cos(2 pi t/12)) = -0.970 statement,
        # computed under three explicit definitions.
        cos_t = np.cos(2.0 * np.pi * np.arange(nt) / 12.0)
        cos_3d = cos_t[:, None, None] * np.ones((1, ny, nx))
        r_pooled = corr(Ty_3d[valid], cos_3d[valid])
        Ty_sp = Ty_3d.mean(axis=(1, 2))[1:-1]
        r_series = corr(Ty_sp, cos_t[1:-1])
        Ty_clim = np.array([
            Ty_3d[np.arange(nt) % 12 == m].mean() for m in range(12)
        ])
        r_clim = corr(Ty_clim, np.cos(2.0 * np.pi * np.arange(12) / 12.0))
        print("[5] r(dT*/dy, cos(2πt/12))   pooled interior = "
              f"{r_pooled:+.4f} | spatial-mean timeseries = {r_series:+.4f} | "
              f"12-month climatology = {r_clim:+.4f}")

    ds.close()
    print("\nDone!")


if __name__ == "__main__":
    run_statistical_inference()
