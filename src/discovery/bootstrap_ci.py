"""
Block bootstrap confidence intervals (100 replicates, block size = 12 months)
on the 0.25° block-averaged Carolinas patch (both unconstrained k>=1 and forced k>=2).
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
    compute_singlevar_terms,
    extract_patch,
    load_coarsened_025,
    stlsq,
)

REGION = "carolinas"
N_BOOTSTRAP = 100
BLOCK_SIZE = 12
TERM_KEYS = [
    "sin", "cos", "T", "T^2", "T_x", "T_y", "T_xx", "T_yy", "T_xy",
    "T*T_x", "T*T_y", "T*T_xx", "T*T_yy", "T*T_xy",
    "T^2*T_x", "T^2*T_y", "T^2*T_xx", "T^2*T_yy", "T^2*T_xy",
]


def discover_stlsq(arr, term_keys, min_support=1, normalize=True):
    terms = compute_singlevar_terms(arr, dx=DX_NATIVE)
    valid_int = np.zeros_like(arr, dtype=bool)
    valid_int[1:-1, 1:-1, 1:-1] = True
    v_idx = valid_int.ravel()

    X = np.column_stack([terms[k].ravel() for k in term_keys])[v_idx]
    dT = np.zeros_like(arr)
    dT[1:-1] = (arr[2:] - arr[:-2]) / 2.0
    y = dT.ravel()[v_idx]
    return stlsq(X, y, thresholds=(0.2, 0.1, 0.05, 0.02), min_support=min_support, normalize=normalize)


def monthly_row_blocks(arr, term_keys):
    """(X, y) rows with their month index, from derivatives of the original series."""
    terms = compute_singlevar_terms(arr, dx=DX_NATIVE)
    dT = np.zeros_like(arr)
    dT[1:-1] = (arr[2:] - arr[:-2]) / 2.0
    valid = np.zeros_like(arr, dtype=bool)
    valid[1:-1, 1:-1, 1:-1] = True
    nt = arr.shape[0]
    X = np.stack([terms[k][valid] for k in term_keys], axis=-1)
    y = dT[valid]
    month = np.broadcast_to(np.arange(nt)[:, None, None], arr.shape)[valid]
    return X, y, month


def seam_free_bootstrap(arr, term_keys, min_support, n_boot=N_BOOTSTRAP,
                        block=BLOCK_SIZE, seed=42, normalize=True):
    """Row-level block bootstrap with no block-join derivative and no wrap (I-08).

    dT/dt and the spatial terms are computed once on the original series, then
    whole 12-month blocks of (X_t, y_t) rows are drawn and stacked.  Every row
    is a real observation pair from the record, so no derivative is taken
    across a block join and nothing is wrapped around the record ends.
    """
    X, y, month = monthly_row_blocks(arr, term_keys)
    n_blocks = arr.shape[0] // block
    block_rows = [
        np.flatnonzero((month >= i * block) & (month < (i + 1) * block))
        for i in range(n_blocks)
    ]
    rng = np.random.default_rng(seed)
    coefs = np.zeros((n_boot, len(term_keys)))
    for b in range(n_boot):
        pick = rng.integers(0, n_blocks, size=n_blocks)
        rows = np.concatenate([block_rows[i] for i in pick])
        coefs[b] = stlsq(X[rows], y[rows], thresholds=(0.2, 0.1, 0.05, 0.02),
                         min_support=min_support, normalize=normalize)
    return coefs


if __name__ == "__main__":
    print("=" * 68)
    print("Seam-Free Block Bootstrap Confidence Intervals (0.25° Carolinas)")
    print("Method: column-normalized STLSQ; derivatives computed before resampling")
    print("=" * 68)

    ds = load_coarsened_025(DATA_PATH)
    patch = extract_patch(ds, REGION, patch_size=PATCH_SIZE_025)
    arr_raw = patch["t2m"].values.astype(np.float64)
    arr = (arr_raw - arr_raw.mean()) / arr_raw.std()
    ds.close()

    key_terms = ["sin", "T^2", "T", "T_y", "T*T_y", "cos", "T_x", "T^2*T_x", "T_xx"]
    for min_sup, label in [(1, "Unconstrained STLSQ (k>=1)"), (2, "Forced Support (k>=2)")]:
        full_c = discover_stlsq(arr, TERM_KEYS, min_support=min_sup, normalize=True)
        boot = seam_free_bootstrap(arr, TERM_KEYS, min_sup, seed=42, normalize=True)
        sel = np.abs(boot) > 1e-10
        print(f"\n--- {label} (seed=42, normalize=True) ---")
        print(f"  {'Term':<10s} {'Full Coef':>10s} {'Sel%':>7s} {'Uncond 95% CI':>22s} {'Cond 95% CI':>22s}")
        for k in key_terms:
            idx = TERM_KEYS.index(k)
            u_lo, u_hi = np.percentile(boot[:, idx], [2.5, 97.5])
            vals = boot[sel[:, idx], idx]
            c_str = (f"[{np.percentile(vals, 2.5):+.3f}, {np.percentile(vals, 97.5):+.3f}]"
                     if len(vals) >= 10 else "(<10 reps)")
            print(f"  {k:<10s} {full_c[idx]:>+10.4f} {sel[:, idx].mean()*100:>6.1f}% "
                  f"[{u_lo:+.3f}, {u_hi:+.3f}]   {c_str}")
    print("Done!")
