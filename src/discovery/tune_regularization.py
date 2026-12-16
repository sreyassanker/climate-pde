"""
Regularization parameter scan at 0.25° block-averaged ERA5 resolution:
evaluates active terms, training R², and autonomous coupled (T, q) 12-month
forward rollout stability across candidate STLSQ thresholds.
"""

import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common import (
    DATA_PATH,
    DX_NATIVE,
    PATCH_SIZE_025,
    deriv_y_2d,
    deriv_y_3d,
    extract_patch,
    load_coarsened_025,
    rk4_step_coupled,
    stlsq,
)


def build_library_and_targets(T, q):
    nt, ny, nx = T.shape
    t_arr = np.arange(nt, dtype=np.float64)
    sin_all = np.sin(2.0 * np.pi * t_arr / 12.0)[:, None, None] * np.ones((1, ny, nx))
    cos_all = np.cos(2.0 * np.pi * t_arr / 12.0)[:, None, None] * np.ones((1, ny, nx))
    T_y_all = deriv_y_3d(T, dx=DX_NATIVE, boundary="onesided")

    terms = {
        "sin": sin_all,
        "cos": cos_all,
        "T": T,
        "q": q,
        "T_y": T_y_all,
        "T*q": T * q,
    }
    names = ["sin", "cos", "T", "q", "T_y", "T*q"]

    dT = np.zeros_like(T)
    dq = np.zeros_like(q)
    dT[1:-1] = (T[2:] - T[:-2]) / 2.0
    dq[1:-1] = (q[2:] - q[:-2]) / 2.0

    v = np.zeros_like(T, dtype=bool)
    v[1:239, 1:-1, 1:-1] = True
    vi = v.ravel()
    X = np.column_stack([terms[n].ravel() for n in names])[vi]
    return X, dT.ravel()[vi], dq.ravel()[vi], names


def evaluate_stability(ds, region_key, threshold):
    patch = extract_patch(ds, region_key, patch_size=PATCH_SIZE_025)
    T_raw = patch["t2m"].values.astype(np.float64)
    q_raw = patch["q"].values.astype(np.float64)
    T = (T_raw - T_raw[:240].mean()) / T_raw[:240].std()
    q = (q_raw - q_raw[:240].mean()) / q_raw[:240].std()

    X, yT, yq, names = build_library_and_targets(T, q)
    cT = stlsq(X, yT, thresholds=(threshold,), min_support=1)
    cq = stlsq(X, yq, thresholds=(threshold,), min_support=1)

    dT_coeffs = {n: float(cT[i]) for i, n in enumerate(names) if abs(cT[i]) > 1e-10}
    dq_coeffs = {n: float(cq[i]) for i, n in enumerate(names) if abs(cq[i]) > 1e-10}
    if not dT_coeffs:
        return dT_coeffs, np.nan, np.nan, np.nan

    def rhs_coupled(Tf, qf, tv):
        sv = np.sin(2.0 * np.pi * tv / 12.0)
        cv = np.cos(2.0 * np.pi * tv / 12.0)
        Ty = deriv_y_2d(Tf, dx=DX_NATIVE, boundary="onesided")
        feats = {"sin": sv, "cos": cv, "T": Tf, "q": qf, "T_y": Ty, "T*q": Tf * qf}
        rT = sum(c * feats[k] for k, c in dT_coeffs.items())
        rq = sum(c * feats[k] for k, c in dq_coeffs.items()) if dq_coeffs else np.zeros_like(qf)
        return rT, rq

    rmse_12 = []
    for start_idx in range(240, len(T) - 12):
        Tc, qc = T[start_idx].copy(), q[start_idx].copy()
        for step in range(12):
            tm = start_idx + step
            for sub in range(10):
                Tc, qc = rk4_step_coupled(Tc, qc, tm + sub * 0.1, 0.1, rhs_coupled)
        if np.any(np.abs(Tc) > 20.0):
            rmse_12.append(np.inf)
        else:
            rmse_12.append(float((Tc.mean() - T[start_idx + 12].mean()) ** 2))

    rmse_tr = float(np.sqrt(np.mean((X @ cT - yT) ** 2)))
    r2_tr = float(1.0 - np.sum((X @ cT - yT) ** 2) / np.sum((yT - yT.mean()) ** 2))
    mean_rmse_12 = float(np.sqrt(np.mean(rmse_12))) if np.all(np.isfinite(rmse_12)) else np.inf
    return dT_coeffs, rmse_tr, r2_tr, mean_rmse_12


if __name__ == "__main__":
    print("=" * 72)
    print("Autonomous Coupled Multi-Var Regularization Scan (0.25°)")
    print("=" * 72)

    ds = load_coarsened_025(DATA_PATH)
    thresholds = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
    for region in ["florida", "ga_al", "carolinas"]:
        print(f"\n--- {region} ---")
        print(f"{'Thresh':>8s} {'Active dT/dt terms':40s} {'Train RMSE':>10s} {'Train R²':>9s} {'12mo RMSE':>10s}")
        print("-" * 82)
        for th in thresholds:
            coeffs, r_tr, r2_tr, r_12 = evaluate_stability(ds, region, th)
            t_str = ", ".join(f"{c:.3f}·{k}" for k, c in coeffs.items()) if coeffs else "(empty)"
            r12_str = f"{r_12:.3f}" if np.isfinite(r_12) else "DIVERGED"
            print(f"{th:>8.2f} {t_str:40s} {r_tr:>10.4f} {r2_tr:>9.3f} {r12_str:>10s}")
    ds.close()
    print("\nDone!")
