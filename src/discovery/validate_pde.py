"""
Single-variable PDE discovery and spatial cross-validation on 0.25° block-averaged ERA5.

1. Evaluates on 0.25° block-averaged ERA5 (avoiding finite differences of bilinearly
   interpolated 0.25° -> 0.05° fields).
2. Reports unconstrained column-normalized STLSQ (min_support=1, which recovers purely temporal sin(2πt/12))
   alongside forced k>=2 (which selects sin + (T*)²; unnormalized raw-column sin + T_y sensitivity shown separately),
   canonical two-term sin + T_y comparisons, and pure temporal harmonic ODEs (1st and 1st+2nd harmonics).
3. Computes non-leaking spatial cross-validation in physical units (K/month) and
   training-scaled normalized units as primary Table 2, and reports target-standardized
   CV separately as a shape-only diagnostic with explicit amplitude-leakage caveats.
4. Evaluates unfiltered MODIS LST cross-product concordance and tendency transfer (finite LST values only; QC layers unavailable).
"""

import sys
from pathlib import Path
import numpy as np
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common import (
    DATA_PATH,
    DX_FINE,
    DX_NATIVE,
    PATCH_SIZE_005,
    PATCH_SIZE_025,
    REGIONS,
    compute_singlevar_terms,
    extract_patch,
    load_coarsened_025,
    stlsq,
)

TERM_KEYS = [
    "sin", "cos", "T", "T^2", "T_x", "T_y", "T_xx", "T_yy", "T_xy",
    "T*T_x", "T*T_y", "T*T_xx", "T*T_yy", "T*T_xy",
    "T^2*T_x", "T^2*T_y", "T^2*T_xx", "T^2*T_yy", "T^2*T_xy",
]


def _fit_patch(patch, dx=DX_NATIVE, min_support=1, normalize=True):
    arr_raw = patch["t2m"].values.astype(np.float64)
    arr_raw = np.where(np.isnan(arr_raw), np.nanmean(arr_raw), arr_raw)
    mu, std = float(arr_raw.mean()), float(arr_raw.std())
    arr = (arr_raw - mu) / std

    terms = compute_singlevar_terms(arr, dx=dx)
    valid_int = np.zeros_like(arr, dtype=bool)
    valid_int[1:-1, 1:-1, 1:-1] = True
    v_idx = valid_int.ravel()

    X = np.column_stack([terms[k].ravel() for k in TERM_KEYS])[v_idx]
    dT = np.zeros_like(arr)
    dT[1:-1] = (arr[2:] - arr[:-2]) / 2.0
    y = dT.ravel()[v_idx]

    coef = stlsq(X, y, thresholds=(0.2, 0.1, 0.05, 0.02), min_support=min_support, normalize=normalize)
    yp = X @ coef
    ss_res = np.sum((y - yp) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    # Pure temporal ODE baselines (1st harmonic and 1st + 2nd harmonic)
    X_ode1 = np.column_stack([terms["sin"].ravel(), terms["cos"].ravel()])[v_idx]
    b_ode1 = np.linalg.lstsq(X_ode1, y, rcond=None)[0]
    r2_ode1 = float(1.0 - np.sum((y - X_ode1 @ b_ode1) ** 2) / ss_tot)

    X_ode2 = np.column_stack([
        terms["sin"].ravel(), terms["cos"].ravel(),
        terms["sin2"].ravel(), terms["cos2"].ravel(),
    ])[v_idx]
    b_ode2 = np.linalg.lstsq(X_ode2, y, rcond=None)[0]
    r2_ode2 = float(1.0 - np.sum((y - X_ode2 @ b_ode2) ** 2) / ss_tot)

    return {
        "coef": coef,
        "keys": TERM_KEYS,
        "r2": r2,
        "mu": mu,
        "std": std,
        "r2_ode1": r2_ode1,
        "r2_ode2": r2_ode2,
    }


def evaluate_transfer(test_patch, train_model, mode="physical", dx=DX_NATIVE):
    """Evaluate discovered dimensionless model on `test_patch`.

    Modes:
      - 'physical': non-leaking K/month units. Target tendency is in K/month;
        model inputs are scaled by train (mu, std) and predicted tendency is scaled
        back by train std (K/month).
      - 'train_scaled': non-leaking dimensionless evaluation using train (mu, std).
      - 'target_scaled': diagnostic shape-only evaluation using test (mu, std).
    """
    arr_raw = test_patch["t2m"].values.astype(np.float64)
    arr_raw = np.where(np.isnan(arr_raw), np.nanmean(arr_raw), arr_raw)

    if mode in ("physical", "train_scaled"):
        mu_ref, std_ref = train_model["mu"], train_model["std"]
    elif mode == "target_scaled":
        mu_ref, std_ref = float(arr_raw.mean()), float(arr_raw.std())
    else:
        raise ValueError(f"Unknown mode: {mode}")

    arr_scaled = (arr_raw - mu_ref) / std_ref
    terms = compute_singlevar_terms(arr_scaled, dx=dx)

    valid_int = np.zeros_like(arr_scaled, dtype=bool)
    valid_int[1:-1, 1:-1, 1:-1] = True
    v_idx = valid_int.ravel()

    X = np.column_stack([terms[k].ravel() for k in train_model["keys"]])[v_idx]
    yp_scaled = X @ train_model["coef"]

    if mode == "physical":
        dT_phys = np.zeros_like(arr_raw)
        dT_phys[1:-1] = (arr_raw[2:] - arr_raw[:-2]) / 2.0
        ya = dT_phys.ravel()[v_idx]
        yp = yp_scaled * train_model["std"]
    else:
        dT_sc = np.zeros_like(arr_scaled)
        dT_sc[1:-1] = (arr_scaled[2:] - arr_scaled[:-2]) / 2.0
        ya = dT_sc.ravel()[v_idx]
        yp = yp_scaled

    rmse = float(np.sqrt(np.mean((yp - ya) ** 2)))
    ss_res = np.sum((yp - ya) ** 2)
    ss_tot = np.sum((ya - ya.mean()) ** 2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return rmse, r2, ya, yp


def _format_eq(coef, keys):
    parts = [f"{c:+.4f}·{k}" for k, c in sorted(zip(keys, coef), key=lambda x: -abs(x[1])) if abs(c) > 1e-10]
    return " ".join(parts) if parts else "0"


if __name__ == "__main__":
    print("=" * 72)
    print("Climate-PDE: 0.25° Block-Averaged Discovery & Non-Leaking Cross-Validation")
    print("=" * 72)

    ds_025 = load_coarsened_025(DATA_PATH)
    regions = ["florida", "ga_al", "carolinas"]

    models_un = {}
    models_k2 = {}
    for reg in regions:
        patch = extract_patch(ds_025, reg, patch_size=PATCH_SIZE_025)
        m_un = _fit_patch(patch, dx=DX_NATIVE, min_support=1)
        m_k2 = _fit_patch(patch, dx=DX_NATIVE, min_support=2)
        models_un[reg] = m_un
        models_k2[reg] = m_k2
        print(f"\n{reg.upper()} (mu={m_un['mu']:.2f} K, std={m_un['std']:.2f} K):")
        print(f"  Unconstrained STLSQ (k>=1): ∂T*/∂t = {_format_eq(m_un['coef'], TERM_KEYS)}  [R²={m_un['r2']:.4f}]")
        print(f"  Forced-support (k>=2):      ∂T*/∂t = {_format_eq(m_k2['coef'], TERM_KEYS)}  [R²={m_k2['r2']:.4f}]")
        print(f"  Pure Temporal ODE (1st har): R²={m_un['r2_ode1']:.4f} | (1st+2nd har): R²={m_un['r2_ode2']:.4f}")

    print(f"\n{'='*72}")
    print("Supplementary Sensitivity: Unnormalized (Raw) STLSQ")
    print("=" * 72)
    for reg in regions:
        patch = extract_patch(ds_025, reg, patch_size=PATCH_SIZE_025)
        r_un = _fit_patch(patch, dx=DX_NATIVE, min_support=1, normalize=False)
        r_k2 = _fit_patch(patch, dx=DX_NATIVE, min_support=2, normalize=False)
        print(f"  {reg.upper():9s} k>=1: {_format_eq(r_un['coef'], TERM_KEYS)} [R²={r_un['r2']:.4f}]")
        print(f"  {reg.upper():9s} k>=2: {_format_eq(r_k2['coef'], TERM_KEYS)} [R²={r_k2['r2']:.4f}]")

    # Forced sin + T_y two-term model for direct comparison with canonical PDE
    models_sin_ty = {}
    for reg in regions:
        patch = extract_patch(ds_025, reg, patch_size=PATCH_SIZE_025)
        arr_raw = patch["t2m"].values.astype(np.float64)
        mu, std = float(arr_raw.mean()), float(arr_raw.std())
        arr = (arr_raw - mu) / std
        terms = compute_singlevar_terms(arr, dx=DX_NATIVE)
        v = np.zeros_like(arr, dtype=bool); v[1:-1, 1:-1, 1:-1] = True; vi = v.ravel()
        dT = np.zeros_like(arr); dT[1:-1] = (arr[2:] - arr[:-2]) / 2.0
        y = dT.ravel()[vi]
        X_st = np.column_stack([terms["sin"].ravel(), terms["T_y"].ravel()])[vi]
        ab = np.linalg.lstsq(X_st, y, rcond=None)[0]
        coef = np.zeros(len(TERM_KEYS))
        coef[TERM_KEYS.index("sin")] = ab[0]
        coef[TERM_KEYS.index("T_y")] = ab[1]
        r2 = float(1.0 - np.sum((y - X_st @ ab) ** 2) / np.sum((y - y.mean()) ** 2))
        models_sin_ty[reg] = {"coef": coef, "keys": TERM_KEYS, "r2": r2, "mu": mu, "std": std}

    for title, mdict, mode in [
        ("PRIMARY TABLE 2: Non-Leaking Physical-Unit CV (K/month) — Unconstrained Model", models_un, "physical"),
        ("Non-Leaking Physical-Unit CV (K/month) — Canonical sin + T_y Model", models_sin_ty, "physical"),
        ("Diagnostic Shape-Only CV (Target-Standardized, Leaks σ_test) — Unconstrained", models_un, "target_scaled"),
    ]:
        print(f"\n{'='*72}\n{title}\n{'='*72}")
        hdr = f"{'Train \\ Test':14s}" + "".join(f"{r:>18s}" for r in regions)
        print(hdr)
        print("-" * 68)
        for tr in regions:
            row = f"{tr:14s}"
            for te in regions:
                patch_te = extract_patch(ds_025, te, patch_size=PATCH_SIZE_025)
                rmse, r2, _, _ = evaluate_transfer(patch_te, mdict[tr], mode=mode, dx=DX_NATIVE)
                row += f"  {rmse:7.3f} / {r2:5.2f} "
            print(row)

    # Unfiltered MODIS LST cross-product concordance and tendency transfer at 0.25° and 0.05°
    print(f"\n{'='*72}\nCROSS-PRODUCT CONCORDANCE (UNFILTERED MODIS): ERA5 T2M vs MODIS LST (MOD11C3)\n{'='*72}")
    ds_005 = xr.open_dataset(DATA_PATH)
    for res_label, dset, psize, dx_val in [("0.25°", ds_025, PATCH_SIZE_025, DX_NATIVE),
                                           ("0.05°", ds_005, PATCH_SIZE_005, DX_FINE)]:
        print(f"\n  [{res_label}]")
        for reg in regions:
            p = extract_patch(dset, reg, patch_size=psize)
            t2m = p["t2m"].values.astype(np.float64)
            lst_avg = (p["lst_day_mod11c3"].values + p["lst_night_mod11c3"].values) / 2.0
            val = np.isfinite(t2m) & np.isfinite(lst_avg)
            corr = float(np.corrcoef(t2m[val], lst_avg[val])[0, 1])
            bias = float(np.mean(lst_avg[val] - t2m[val]))
            rmse_s = float(np.sqrt(np.mean((lst_avg[val] - t2m[val]) ** 2)))

            nt, ny, nx = lst_avg.shape
            lst_norm = (lst_avg - np.nanmean(lst_avg)) / max(np.nanstd(lst_avg), 1e-10)
            dLST = np.zeros_like(lst_norm)
            dLST[1:-1] = (lst_norm[2:] - lst_norm[:-2]) / 2.0
            LST_y = np.zeros_like(lst_norm)
            LST_y[:, 1:-1, :] = (lst_norm[:, 2:, :] - lst_norm[:, :-2, :]) / (2.0 * dx_val)
            sin_3d = np.sin(2.0 * np.pi * np.arange(nt) / 12.0)[:, None, None] * np.ones((1, ny, nx))

            val_t = np.zeros_like(lst_norm, dtype=bool)
            val_t[1:-1, 1:-1, 1:-1] = (
                np.isfinite(lst_avg[2:, 1:-1, 1:-1])
                & np.isfinite(lst_avg[:-2, 1:-1, 1:-1])
                & np.isfinite(lst_avg[1:-1, 2:, 1:-1])
                & np.isfinite(lst_avg[1:-1, :-2, 1:-1])
            )
            y_l = dLST[val_t]
            ss_tot_l = np.sum((y_l - y_l.mean()) ** 2)
            a_reg = float(models_sin_ty[reg]["coef"][TERM_KEYS.index("sin")])
            b_reg = float(models_sin_ty[reg]["coef"][TERM_KEYS.index("T_y")])
            r2_sin = float(1.0 - np.sum((y_l - a_reg * sin_3d[val_t]) ** 2) / ss_tot_l)
            r2_pde = float(1.0 - np.sum((y_l - (a_reg * sin_3d[val_t] + b_reg * LST_y[val_t])) ** 2) / ss_tot_l)
            print(f"    {reg.upper():10s}: r={corr:.4f}, bias={bias:+.2f} K, RMSE={rmse_s:.2f} K | "
                  f"R²(sin)={r2_sin:.3f}, R²(sin+T_y)={r2_pde:.3f}, ΔR²={r2_pde - r2_sin:+.4f}")

    ds_005.close()
    ds_025.close()
    print("\nDone!")
