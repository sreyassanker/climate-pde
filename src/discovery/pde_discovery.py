"""
Weak-form (PySINDy WeakPDELibrary) PDE discovery on deseasonalized anomalies
(0.05° 32×32 quadrature grids) and threshold/subset sensitivity analysis on
0.25° block-averaged ERA5 (reproducing Supplementary Table 2 of the manuscript).
"""

import sys
from pathlib import Path
import numpy as np
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pysindy import SINDy
from pysindy.feature_library import PolynomialLibrary, WeakPDELibrary
from pysindy.optimizers import STLSQ
from pysindy.differentiation import FiniteDifference

from common import (
    DATA_PATH,
    DX_NATIVE,
    PATCH_SIZE_005,
    PATCH_SIZE_025,
    REGIONS,
    compute_singlevar_terms,
    extract_patch,
    load_coarsened_025,
    stlsq,
)

OUT_PATH = PROJECT_ROOT / "output"
OUT_PATH.mkdir(exist_ok=True)


def deseasonalize(arr, n_years=None, n_months=12):
    """Remove the 12-month climatological cycle."""
    if n_years is None:
        if arr.shape[0] % n_months != 0:
            raise ValueError(f"Expected time length divisible by {n_months}, got {arr.shape[0]}")
        n_years = arr.shape[0] // n_months
    clim = arr.reshape(n_years, n_months, *arr.shape[1:]).mean(axis=0)
    anom = arr - np.tile(clim, (n_years, 1, 1))
    return anom, clim


def run_pde_discovery(patch_ds, region_name, variables, use_anomalies=True):
    """Run weak SINDy PDE discovery on a 0.05° 32×32 quadrature patch."""
    print(f"\n{'='*60}")
    mode = "anomalies" if use_anomalies else "raw"
    print(f"WSINDy (0.05° quadrature): {region_name} [{', '.join(variables)}] ({mode})")
    nt = len(patch_ds.time)

    arrays = []
    for v in variables:
        arr = patch_ds[v].values.astype(np.float64)
        arr = np.where(np.isnan(arr), 0.0, arr)
        if use_anomalies:
            arr, _ = deseasonalize(arr)
        arr = (arr - arr.mean()) / max(arr.std(), 1e-10)
        arrays.append(arr)

    u = np.stack([a.transpose(2, 1, 0) for a in arrays], axis=-1)
    x, y = patch_ds.lon.values, patch_ds.lat.values
    t_grid = np.arange(nt, dtype=float)
    X, Y, T = np.meshgrid(x, y, t_grid, indexing="ij")
    spatiotemporal_grid = np.stack([X, Y, T], axis=-1)

    np.random.seed(42)
    func_lib = PolynomialLibrary(degree=2, include_bias=False)
    weak_lib = WeakPDELibrary(
        function_library=func_lib,
        derivative_order=2,
        spatiotemporal_grid=spatiotemporal_grid,
        include_interaction=True,
        include_bias=False,
        K=300,
        p=4,
    )

    found = False
    threshold_used = np.nan
    for thresh in [0.02, 0.05, 0.1, 0.2, 0.5]:
        optimizer = STLSQ(threshold=thresh, alpha=0.01, max_iter=30)
        model = SINDy(
            feature_library=weak_lib,
            optimizer=optimizer,
            differentiation_method=FiniteDifference(axis=-2),
        )
        model.fit(u, t=t_grid, feature_names=variables)
        coefs = model.coefficients()
        nz = int(np.sum(np.abs(coefs) > 1e-10))
        if 1 <= nz <= 12:
            print(f"  -> Found {nz} nonzero terms (threshold={thresh:.4e})")
            model.print()
            found = True
            threshold_used = float(thresh)
            break

    if found:
        coefs = model.coefficients()
        features = model.get_feature_names()
        unthr_max = np.nan
        status = "thresholded"
    else:
        # I-13: no threshold leaves a non-empty active set.  The loop's last
        # model (threshold 0.5) was being saved, which did not match the
        # "empty active set" printout above.  Save an explicit all-zero
        # coefficient matrix instead and record the unthresholded scale.
        opt = STLSQ(threshold=0.0, alpha=0.0)
        m = SINDy(
            feature_library=weak_lib,
            optimizer=opt,
            differentiation_method=FiniteDifference(axis=-2),
        )
        m.fit(u, t=t_grid, feature_names=variables)
        model = m
        features = m.get_feature_names()
        coefs = np.zeros_like(m.coefficients())
        unthr_max = float(np.max(np.abs(m.coefficients())))
        status = "empty_active_set"
        print(f"  -> Empty active set under all standard thresholds (lambda >= 0.02); "
              f"unthresholded max |coef| = {unthr_max:.4e}. "
              "Saved coefficients are all zero.")

    np.savez(
        OUT_PATH / f"results_{region_name}_{'_'.join(variables)}_{mode}.npz",
        coefficients=coefs,
        features=features,
        vars=variables,
        threshold_used=np.array(threshold_used),
        unthresholded_max_abs_coef=np.array(unthr_max),
        status=np.array(status),
    )
    return model, coefs, features


def run_sensitivity():
    """Sensitivity analysis on 0.25° Carolinas patch across thresholds and subsets."""
    print("=" * 72)
    print("SENSITIVITY ANALYSIS (0.25° Carolinas, t2m): Unconstrained vs k>=2")
    print("=" * 72)

    ds = load_coarsened_025(DATA_PATH)
    patch = extract_patch(ds, "carolinas", patch_size=PATCH_SIZE_025)

    threshold_sets = [
        [0.1, 0.05, 0.02, 0.01, 0.005],
        [0.2, 0.1, 0.05, 0.02],
        [0.05, 0.02, 0.01],
        [0.1, 0.05, 0.02, 0.01, 0.005, 0.001],
    ]
    subsets = [slice(None), slice(12, None), slice(None, -12)]
    term_keys = [
        "sin", "cos", "T", "T^2", "T_x", "T_y", "T_xx", "T_yy", "T_xy",
        "T*T_x", "T*T_y", "T*T_xx", "T*T_yy", "T*T_xy",
        "T^2*T_x", "T^2*T_y", "T^2*T_xx", "T^2*T_yy", "T^2*T_xy",
    ]

    for min_sup, label in [(1, "Unconstrained (k>=1)"), (2, "Forced support (k>=2)")]:
        print(f"\n--- {label} ---")
        print(f"{'Thresholds':>36s}  {'full':>24s}  {'t>=12':>24s}  {'t<=276':>24s}")
        print("-" * 116)
        for ts in threshold_sets:
            ts_label = f"[{', '.join(f'{t:.3f}' for t in ts)}]"
            row = f"{ts_label:>36s}"
            for s in subsets:
                arr = patch["t2m"].values[s].astype(np.float64)
                arr = (arr - arr.mean()) / arr.std()
                terms = compute_singlevar_terms(arr, dx=DX_NATIVE)
                v = np.zeros_like(arr, dtype=bool)
                v[1:-1, 1:-1, 1:-1] = True
                vi = v.ravel()
                X = np.column_stack([terms[k].ravel() for k in term_keys])[vi]
                dT = np.zeros_like(arr)
                dT[1:-1] = (arr[2:] - arr[:-2]) / 2.0
                y = dT.ravel()[vi]
                coef = stlsq(X, y, thresholds=ts, min_support=min_sup)
                parts = [tk for cv, tk in sorted(zip(coef, term_keys), key=lambda x: -abs(x[0])) if abs(cv) > 1e-10]
                desc = " + ".join(parts) if parts else "0"
                row += f"  {desc:>24s}"
            print(row)

    ds.close()


if __name__ == "__main__":
    if "--sensitivity" in sys.argv:
        run_sensitivity()
        sys.exit(0)

    use_anomalies = "--raw" not in sys.argv
    # Use 32x32 grid for WSINDy test-function quadrature (WeakPDELibrary integrates u
    # against smooth test functions rather than computing finite differences of u).
    ds = xr.open_dataset(DATA_PATH)
    for region in REGIONS:
        patch = extract_patch(ds, region, patch_size=PATCH_SIZE_005)
        run_pde_discovery(patch, region, ["t2m"], use_anomalies=use_anomalies)
        run_pde_discovery(patch, region, ["t2m", "q"], use_anomalies=use_anomalies)
    ds.close()
