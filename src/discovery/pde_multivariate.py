"""
Multivariate coupled PDE discovery for temperature (t2m) and specific humidity (q)
at 0.25° block-averaged ERA5 resolution.

1. Uses standardized T*, q*, P* (eliminating raw Kelvin collinearity r=0.99998).
2. Discovers and reports BOTH ∂T*/∂t and ∂q*/∂t equations for all three regions.
3. Evaluates non-leaking physical-unit (K/month) and standardized spatial CV for
   multivariate vs single-variable models, and compares ΔR² against a 2nd-harmonic
   pure temporal ODE.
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
    deriv_x_3d,
    deriv_y_3d,
    extract_patch,
    load_coarsened_025,
    stlsq,
)

CANDIDATES = [
    "sin", "cos", "T", "q", "T_y", "T_x", "q_y", "q_x",
    "T_xx", "T_yy", "T^2", "q^2", "T*q", "T*pr", "q*pr",
    "T*T_y", "T*T_x", "q*q_y", "T*q_y", "q*T_y", "T*T_xx",
]


def get_standardized(patch):
    arrs, params = {}, {}
    for name in ["t2m", "q", "precip"]:
        a = patch[name].values.astype(np.float64)
        a = np.where(np.isnan(a), np.nanmean(a), a)
        mu, sd = float(a.mean()), max(float(a.std()), 1e-10)
        arrs[name] = (a - mu) / sd
        params[name] = (mu, sd)
    return arrs["t2m"], arrs["q"], arrs["precip"], params


def build_terms(T, q, pr, dx=DX_NATIVE):
    nt, ny, nx = T.shape
    t_arr = np.arange(nt, dtype=np.float64)
    sin = np.sin(2.0 * np.pi * t_arr / 12.0)[:, None, None] * np.ones((1, ny, nx))
    cos = np.cos(2.0 * np.pi * t_arr / 12.0)[:, None, None] * np.ones((1, ny, nx))
    sin2 = np.sin(4.0 * np.pi * t_arr / 12.0)[:, None, None] * np.ones((1, ny, nx))
    cos2 = np.cos(4.0 * np.pi * t_arr / 12.0)[:, None, None] * np.ones((1, ny, nx))

    T_y = deriv_y_3d(T, dx=dx, boundary="zero")
    T_x = deriv_x_3d(T, dx=dx, boundary="zero")
    q_y = deriv_y_3d(q, dx=dx, boundary="zero")
    q_x = deriv_x_3d(q, dx=dx, boundary="zero")
    T_xx = np.zeros_like(T)
    T_yy = np.zeros_like(T)
    T_xx[:, :, 1:-1] = (T[:, :, 2:] - 2.0 * T[:, :, 1:-1] + T[:, :, :-2]) / dx**2
    T_yy[:, 1:-1, :] = (T[:, 2:, :] - 2.0 * T[:, 1:-1, :] + T[:, :-2, :]) / dx**2

    return {
        "sin": sin, "cos": cos, "sin2": sin2, "cos2": cos2,
        "T": T, "q": q, "pr": pr,
        "T_y": T_y, "T_x": T_x, "q_y": q_y, "q_x": q_x,
        "T_xx": T_xx, "T_yy": T_yy,
        "T^2": T**2, "q^2": q**2,
        "T*q": T * q, "T*pr": T * pr, "q*pr": q * pr,
        "T*T_y": T * T_y, "T*T_x": T * T_x,
        "q*q_y": q * q_y, "T*q_y": T * q_y, "q*T_y": q * T_y,
        "T*T_xx": T * T_xx,
    }


def discover(ds, target_var, region, thresholds=(0.1, 0.05, 0.02)):
    patch = extract_patch(ds, region, patch_size=PATCH_SIZE_025)
    T, q, pr, params = get_standardized(patch)
    terms = build_terms(T, q, pr)

    target = T if target_var == "t2m" else q
    v = np.zeros_like(target, dtype=bool)
    v[1:-1, 1:-1, 1:-1] = True
    vi = v.ravel()

    X = np.column_stack([terms[n].ravel() for n in CANDIDATES])[vi]
    dY = np.zeros_like(target)
    dY[1:-1] = (target[2:] - target[:-2]) / 2.0
    y = dY.ravel()[vi]

    coef = stlsq(X, y, thresholds=thresholds, min_support=1)
    yp = X @ coef
    ss_t = np.sum((y - y.mean()) ** 2)
    r2 = float(1.0 - np.sum((y - yp) ** 2) / ss_t) if ss_t > 0 else 0.0

    # 2nd-harmonic pure temporal ODE baseline
    X_o2 = np.column_stack([terms[k].ravel() for k in ("sin", "cos", "sin2", "cos2")])[vi]
    b_o2 = np.linalg.lstsq(X_o2, y, rcond=None)[0]
    r2_o2 = float(1.0 - np.sum((y - X_o2 @ b_o2) ** 2) / ss_t)

    return coef, CANDIDATES, r2, r2_o2, params


def evaluate(ds, target_var, region, train_model, mode="physical"):
    patch = extract_patch(ds, region, patch_size=PATCH_SIZE_025)
    raw = {
        v: np.where(np.isnan(patch[v].values), np.nanmean(patch[v].values), patch[v].values).astype(np.float64)
        for v in ["t2m", "q", "precip"]
    }
    if mode == "physical":
        p_ref = train_model["params"]
        T = (raw["t2m"] - p_ref["t2m"][0]) / p_ref["t2m"][1]
        q = (raw["q"] - p_ref["q"][0]) / p_ref["q"][1]
        pr = (raw["precip"] - p_ref["precip"][0]) / p_ref["precip"][1]
    else:
        T, q, pr, _ = get_standardized(patch)

    terms = build_terms(T, q, pr)
    v = np.zeros_like(T, dtype=bool)
    v[1:-1, 1:-1, 1:-1] = True
    vi = v.ravel()

    X = np.column_stack([terms[n].ravel() for n in train_model["names"]])[vi]
    yp_sc = X @ train_model["coef"]

    if mode == "physical":
        arr_phys = raw[target_var]
        dY = np.zeros_like(arr_phys)
        dY[1:-1] = (arr_phys[2:] - arr_phys[:-2]) / 2.0
        ya = dY.ravel()[vi]
        yp = yp_sc * train_model["params"][target_var][1]
    else:
        tgt = T if target_var == "t2m" else q
        dY = np.zeros_like(tgt)
        dY[1:-1] = (tgt[2:] - tgt[:-2]) / 2.0
        ya = dY.ravel()[vi]
        yp = yp_sc

    rmse = float(np.sqrt(np.mean((yp - ya) ** 2)))
    ss_r = np.sum((yp - ya) ** 2)
    ss_t = np.sum((ya - ya.mean()) ** 2)
    r2 = float(1.0 - ss_r / ss_t) if ss_t > 0 else 0.0
    return rmse, r2


if __name__ == "__main__":
    print("=" * 72)
    print("Multi-Variable Coupled PDE Discovery (0.25° Block-Averaged ERA5)")
    print("=" * 72)

    ds = load_coarsened_025(DATA_PATH)
    regions = ["florida", "ga_al", "carolinas"]

    for target in ["t2m", "q"]:
        print(f"\n--- Target: ∂({target})/∂t ---")
        models = {}
        for reg in regions:
            coef, names, r2, r2_o2, params = discover(ds, target, reg)
            models[reg] = {"coef": coef, "names": names, "r2": r2, "r2_o2": r2_o2, "params": params}
            parts = [f"{c:+.4f}·{n}" for c, n in sorted(zip(coef, names), key=lambda x: -abs(x[0])) if abs(c) > 1e-10]
            print(f"  {reg:10s}: ∂/∂t = {' '.join(parts)}  [R²={r2:.3f}, ODE2 R²={r2_o2:.3f}]")

        for mode_label, mode in [("Physical-Unit CV (non-leaking)", "physical"),
                                 ("Target-Standardized CV (diagnostic)", "target_scaled")]:
            print(f"\n  {mode_label} (RMSE / R²):")
            print(f"  {'':12s} {'FL':>16s} {'GA/AL':>16s} {'NC':>16s}")
            print(f"  {'-'*62}")
            for tr in regions:
                line = f"  {tr:12s}"
                for te in regions:
                    rmse, r2 = evaluate(ds, target, te, models[tr], mode=mode)
                    line += f"{rmse:8.4f}/{r2:5.2f}  "
                print(line)

    ds.close()
    print("\nDone!")
