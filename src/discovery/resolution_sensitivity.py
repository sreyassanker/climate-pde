"""
Resolution sensitivity analysis: compares discovered PDE structure and coefficients
between 0.25° (block-averaged ERA5, primary) and 0.05° (bilinearly upsampled ERA5)
across Florida, GA/AL, and Carolinas (Supplementary Table 1).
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
    deriv_x_3d,
    deriv_y_3d,
    extract_patch,
    load_coarsened_025,
    stlsq,
)


def get_data(patch):
    arrs = {}
    for name in ["t2m", "q"]:
        a = patch[name].values.astype(np.float64)
        a = np.where(np.isnan(a), np.nanmean(a), a)
        mu, s = a.mean(), max(a.std(), 1e-10)
        arrs[name] = (a - mu) / s
    return arrs["t2m"], arrs["q"]


def build_terms(T, q, dx):
    nt, ny, nx = T.shape
    t_arr = np.arange(nt, dtype=np.float64)
    sin = np.sin(2.0 * np.pi * t_arr / 12.0)[:, None, None] * np.ones((1, ny, nx))
    cos = np.cos(2.0 * np.pi * t_arr / 12.0)[:, None, None] * np.ones((1, ny, nx))
    T_y = deriv_y_3d(T, dx=dx, boundary="zero")
    T_x = deriv_x_3d(T, dx=dx, boundary="zero")
    q_y = deriv_y_3d(q, dx=dx, boundary="zero")
    q_x = deriv_x_3d(q, dx=dx, boundary="zero")
    T_xx = np.zeros_like(T)
    T_yy = np.zeros_like(T)
    T_xx[:, :, 1:-1] = (T[:, :, 2:] - 2.0 * T[:, :, 1:-1] + T[:, :, :-2]) / dx**2
    T_yy[:, 1:-1, :] = (T[:, 2:, :] - 2.0 * T[:, 1:-1, :] + T[:, :-2, :]) / dx**2

    names = [
        "1", "sin", "cos", "T", "q", "T_y", "T_x", "T_xx", "T_yy",
        "q_y", "q_x", "T^2", "q^2", "T*q", "T*T_y", "T*q_y", "q*T_y", "T*T_xx",
    ]
    terms = {
        "1": np.ones_like(T), "sin": sin, "cos": cos,
        "T": T, "q": q, "T_y": T_y, "T_x": T_x, "T_xx": T_xx, "T_yy": T_yy,
        "q_y": q_y, "q_x": q_x, "T^2": T**2, "q^2": q**2, "T*q": T * q,
        "T*T_y": T * T_y, "T*q_y": T * q_y, "q*T_y": q * T_y, "T*T_xx": T * T_xx,
    }
    return terms, names


def discover(T, q, dx):
    terms, names = build_terms(T, q, dx)
    v = np.zeros_like(T, dtype=bool)
    v[1:-1, 1:-1, 1:-1] = True
    vi = v.ravel()
    Xv = np.column_stack([terms[n].ravel() for n in names])[vi]
    dT = np.zeros_like(T)
    dT[1:-1] = (T[2:] - T[:-2]) / 2.0
    yv = dT.ravel()[vi]

    coef = stlsq(Xv, yv, thresholds=(0.05, 0.02), min_support=1)
    yp = Xv @ coef
    r2 = 1.0 - np.sum((yv - yp) ** 2) / np.sum((yv - yv.mean()) ** 2)
    return dict(zip(names, coef)), float(r2)


if __name__ == "__main__":
    print("=" * 72)
    print("Resolution sensitivity comparison: 0.25° (native) vs 0.05° (upsampled)")
    print("=" * 72)

    ds_005 = xr.open_dataset(DATA_PATH)
    ds_025 = load_coarsened_025(DATA_PATH)

    for region in ["florida", "ga_al", "carolinas"]:
        print(f"\n--- {region} ---")
        for label, dset, dx, psize in [("0.25°", ds_025, DX_NATIVE, PATCH_SIZE_025),
                                       ("0.05°", ds_005, DX_FINE, PATCH_SIZE_005)]:
            patch = extract_patch(dset, region, patch_size=psize)
            T, q = get_data(patch)
            coeffs, r2 = discover(T, q, dx)
            n_terms = sum(1 for v in coeffs.values() if abs(v) > 1e-10)
            print(f"  {label}: R²={r2:.3f}, active_terms={n_terms}, "
                  f"sin={coeffs['sin']:.3f}, T_y={coeffs['T_y']:.3f}, T·q={coeffs['T*q']:.3f}")

    ds_005.close()
    ds_025.close()
    print("\nDone!")
