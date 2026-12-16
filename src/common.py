"""
Shared utilities for Climate-PDE discovery, cross-validation, and forward integration.

Provides 0.25° block-averaging (avoiding differentiation of 0.25° -> 0.05° bilinearly
upsampled ERA5 fields), patch extraction, boundary-safe finite differences, STLSQ
regression, and RK4 integration helpers.
"""

import numpy as np
import xarray as xr
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data/climate_multivariate.nc"

DX_FINE = 0.05
# Spacing of the 0.25° analysis grid.  The name is historical and is kept so
# that no import breaks: this is the grid of a 5x5 block mean of the 0.05°
# harmonized archive (itself ERA5 bilinearly resampled), not native ERA5 output.
DX_NATIVE = 0.25
PATCH_SIZE_005 = 32
PATCH_SIZE_025 = 6

REGIONS = {
    "florida":   {"lat": (25.0, 30.0), "lon": (-83.0, -80.0), "label": "Florida"},
    "ga_al":     {"lat": (30.0, 34.0), "lon": (-88.0, -82.0), "label": "GA/AL"},
    "carolinas": {"lat": (33.0, 35.0), "lon": (-83.0, -77.0), "label": "Carolinas"},
}


def load_coarsened_025(data_path=DATA_PATH, min_land_frac=0.5):
    """Load dataset and coarsen 5x5 blocks onto the 0.25° analysis grid.

    0.25° block-averaged ERA5 (5x5 block mean of the 0.05° harmonized archive).
    The archive is ERA5 bilinearly resampled onto a half-cell-offset 0.05° grid,
    so these are block means of an interpolated product, not native ERA5 0.25°
    values; the block centres sit 0.125° from the ERA5 0.25° node centres.

    Returns an xarray.Dataset with 0.25° coordinates and a boolean `land_mask`
    (True where >= `min_land_frac` of the 5x5 CHIRPS cells have valid land precip).
    """
    ds = xr.open_dataset(data_path)
    nt, ny, nx = ds["t2m"].shape
    ny_c, nx_c = ny // 5, nx // 5
    lat_c = ds.lat.values[: ny_c * 5].reshape(ny_c, 5).mean(axis=1)
    lon_c = ds.lon.values[: nx_c * 5].reshape(nx_c, 5).mean(axis=1)

    pr_blocks = ds["precip"].values[:, : ny_c * 5, : nx_c * 5].reshape(nt, ny_c, 5, nx_c, 5)
    land_frac = np.any(np.isfinite(pr_blocks), axis=0).mean(axis=(1, 3))
    land_mask = land_frac >= min_land_frac

    data_vars = {}
    for var in ds.data_vars:
        arr = ds[var].values[:, : ny_c * 5, : nx_c * 5].reshape(nt, ny_c, 5, nx_c, 5)
        # Ocean blocks are all-NaN: sum the finite values and divide by their
        # count instead of calling nanmean, which warns on an empty slice.
        finite = np.isfinite(arr)
        n_ok = finite.sum(axis=(2, 4))
        tot = np.where(finite, arr, 0.0).sum(axis=(2, 4))
        blk_mean = np.full(tot.shape, np.nan, dtype=np.float64)
        np.divide(tot, n_ok, out=blk_mean, where=n_ok > 0)
        data_vars[var] = (("time", "lat", "lon"), blk_mean.astype(np.float64))

    data_vars["land_mask"] = (("lat", "lon"), land_mask)
    ds_025 = xr.Dataset(
        data_vars=data_vars,
        coords={"time": ds.time.values, "lat": lat_c, "lon": lon_c},
    )
    ds.close()
    return ds_025


def extract_patch(ds, region_key, patch_size=PATCH_SIZE_025, require_land=True):
    """Extract a centered square patch for `region_key` from `ds`."""
    r = REGIONS[region_key]
    lat_s = ds.lat.sel(lat=slice(r["lat"][0], r["lat"][1]))
    lon_s = ds.lon.sel(lon=slice(r["lon"][0], r["lon"][1]))
    ci, cj = len(lat_s) // 2, len(lon_s) // 2
    h = patch_size // 2
    patch = ds.sel(
        lat=slice(lat_s.values[ci - h], lat_s.values[ci + h - 1]),
        lon=slice(lon_s.values[cj - h], lon_s.values[cj + h - 1]),
    )
    if require_land:
        # Explicit checks, not asserts: asserts are stripped under `python -O`.
        if "land_mask" in patch:
            if not bool(np.all(patch["land_mask"].values)):
                raise ValueError(f"Non-land cells in {region_key}!")
        elif "precip" in patch:
            if not np.all(np.any(np.isfinite(patch["precip"].values), axis=0)):
                raise ValueError(f"Non-land cells in {region_key}!")
    return patch


def land_pixel_standardization(arr):
    """Per-pixel time mean and population std that skip all-NaN (ocean) pixels.

    Works on a (nt, ny, nx) array and returns two (ny, nx) arrays.  Pixels with
    no finite value keep a NaN mean, so they stay NaN after standardization
    (no fill value is written).  Pixels with a degenerate std get std 1.
    No `Mean of empty slice` warning is raised.
    """
    arr = np.asarray(arr, dtype=np.float64)
    finite = np.isfinite(arr)
    n_ok = finite.sum(axis=0).astype(np.float64)
    has = n_ok > 0
    mu = np.full(arr.shape[1:], np.nan, dtype=np.float64)
    np.divide(np.where(finite, arr, 0.0).sum(axis=0), n_ok, out=mu, where=has)
    dev2 = np.where(finite, (arr - mu) ** 2, 0.0).sum(axis=0)
    var = np.full(arr.shape[1:], np.nan, dtype=np.float64)
    np.divide(dev2, n_ok, out=var, where=has)
    sd = np.sqrt(var)
    sd[~np.isfinite(sd) | (sd < 1e-10)] = 1.0
    return mu, sd


def deriv_y_3d(F, dx=DX_NATIVE, boundary="onesided"):
    """Meridional derivative ∂F/∂y for (nt, ny, nx) array."""
    d = np.zeros_like(F, dtype=np.float64)
    d[:, 1:-1, :] = (F[:, 2:, :] - F[:, :-2, :]) / (2.0 * dx)
    if boundary == "onesided":
        d[:, 0, :] = (F[:, 1, :] - F[:, 0, :]) / dx
        d[:, -1, :] = (F[:, -1, :] - F[:, -2, :]) / dx
    return d


def deriv_x_3d(F, dx=DX_NATIVE, boundary="onesided"):
    """Zonal derivative ∂F/∂x for (nt, ny, nx) array."""
    d = np.zeros_like(F, dtype=np.float64)
    d[:, :, 1:-1] = (F[:, :, 2:] - F[:, :, :-2]) / (2.0 * dx)
    if boundary == "onesided":
        d[:, :, 0] = (F[:, :, 1] - F[:, :, 0]) / dx
        d[:, :, -1] = (F[:, :, -1] - F[:, :, -2]) / dx
    return d


def deriv_y_2d(F, dx=DX_NATIVE, boundary="onesided"):
    """Meridional derivative ∂F/∂y for 2D (ny, nx) field."""
    d = np.zeros_like(F, dtype=np.float64)
    d[1:-1, :] = (F[2:, :] - F[:-2, :]) / (2.0 * dx)
    if boundary == "onesided":
        d[0, :] = (F[1, :] - F[0, :]) / dx
        d[-1, :] = (F[-1, :] - F[-2, :]) / dx
    return d


def deriv_x_2d(F, dx=DX_NATIVE, boundary="onesided"):
    """Zonal derivative ∂F/∂x for 2D (ny, nx) field."""
    d = np.zeros_like(F, dtype=np.float64)
    d[:, 1:-1] = (F[:, 2:] - F[:, :-2]) / (2.0 * dx)
    if boundary == "onesided":
        d[:, 0] = (F[:, 1] - F[:, 0]) / dx
        d[:, -1] = (F[:, -1] - F[:, -2]) / dx
    return d


def land_derivative_stencil(land_mask, dy=DX_NATIVE):
    """Flat (above, below, spacing) index triple for ∂/∂y among land cells only.

    For each land cell the stencil is the nearest land cell above and the
    nearest land cell below in the same grid column (central in index space,
    correct for the non-uniform gap left by ocean).  At the ends of a column
    the cell is paired with itself, so the gradient is exactly zero (neutral,
    flux-free end condition).  Land cells never read an ocean cell, so no fill
    value can enter the derivative.  Non-land cells get a zero stencil.
    """
    ny, nx = land_mask.shape
    A = np.arange(ny * nx, dtype=np.int64).reshape(ny, nx).copy()
    B = A.copy()
    den = np.ones((ny, nx), dtype=np.float64)
    for j in range(nx):
        rows = np.flatnonzero(land_mask[:, j])
        for i in rows:
            up = rows[rows > i]
            dn = rows[rows < i]
            if up.size and dn.size:
                a, b = int(up[0]), int(dn[-1])   # central, land neighbours only
            else:
                a = b = int(i)                   # closed end: zero gradient
            A[i, j] = a * nx + j
            B[i, j] = b * nx + j
            den[i, j] = max(a - b, 1) * dy
    return A.ravel(), B.ravel(), den.ravel()


def make_land_ddy(A, B, den):
    """Build a ∂/∂y callable from a `land_derivative_stencil` triple."""
    def ddy(F):
        f = np.asarray(F, dtype=np.float64).ravel()
        return ((f[A] - f[B]) / den).reshape(F.shape)
    return ddy


def deriv_y_land(F, land_mask, dy=DX_NATIVE):
    """Meridional derivative of a 2D or 3D field with land-only stencils.

    This is the canonical land-only ∂/∂y used by the analysis and the figure
    scripts.  Ocean cells are never read.  Cells outside the land mask get a
    degenerate stencil and return 0.
    """
    F = np.asarray(F, dtype=np.float64)
    land_mask = np.asarray(land_mask, dtype=bool)
    if F.shape[-2:] != land_mask.shape:
        raise ValueError(
            f"field shape {F.shape} does not match land mask {land_mask.shape}"
        )
    A, B, den = land_derivative_stencil(land_mask, dy=dy)
    if F.ndim == 2:
        f = F.ravel()
        return ((f[A] - f[B]) / den).reshape(F.shape)
    if F.ndim == 3:
        f = np.ascontiguousarray(F).reshape(F.shape[0], -1)
        return ((f[:, A] - f[:, B]) / den).reshape(F.shape)
    raise ValueError(f"deriv_y_land expects a 2D or 3D array, got {F.ndim}D")


def compute_singlevar_terms(arr, dx=DX_NATIVE):
    """Compute single-variable candidate terms for (nt, ny, nx) array."""
    nt, ny, nx = arr.shape
    T = arr.astype(np.float64)
    T_x = deriv_x_3d(T, dx=dx, boundary="zero")
    T_y = deriv_y_3d(T, dx=dx, boundary="zero")
    T_xx = np.zeros_like(T)
    T_yy = np.zeros_like(T)
    T_xy = np.zeros_like(T)
    T_xx[:, :, 1:-1] = (T[:, :, 2:] - 2.0 * T[:, :, 1:-1] + T[:, :, :-2]) / dx**2
    T_yy[:, 1:-1, :] = (T[:, 2:, :] - 2.0 * T[:, 1:-1, :] + T[:, :-2, :]) / dx**2
    T_xy[:, 1:-1, 1:-1] = (
        T[:, 2:, 2:] - T[:, 2:, :-2] - T[:, :-2, 2:] + T[:, :-2, :-2]
    ) / (4.0 * dx * dx)

    t_arr = np.arange(nt, dtype=np.float64)
    sin1 = np.sin(2.0 * np.pi * t_arr / 12.0)[:, None, None] * np.ones((1, ny, nx))
    cos1 = np.cos(2.0 * np.pi * t_arr / 12.0)[:, None, None] * np.ones((1, ny, nx))
    sin2 = np.sin(4.0 * np.pi * t_arr / 12.0)[:, None, None] * np.ones((1, ny, nx))
    cos2 = np.cos(4.0 * np.pi * t_arr / 12.0)[:, None, None] * np.ones((1, ny, nx))

    return {
        "1": np.ones_like(T),
        "sin": sin1,
        "cos": cos1,
        "sin2": sin2,
        "cos2": cos2,
        "T": T,
        "T^2": T**2,
        "T_x": T_x,
        "T_y": T_y,
        "T_xx": T_xx,
        "T_yy": T_yy,
        "T_xy": T_xy,
        "T*T_x": T * T_x,
        "T*T_y": T * T_y,
        "T*T_xx": T * T_xx,
        "T*T_yy": T * T_yy,
        "T*T_xy": T * T_xy,
        "T^2*T_x": T**2 * T_x,
        "T^2*T_y": T**2 * T_y,
        "T^2*T_xx": T**2 * T_xx,
        "T^2*T_yy": T**2 * T_yy,
        "T^2*T_xy": T**2 * T_xy,
    }


def stlsq(X, y, thresholds=(0.2, 0.1, 0.05, 0.02), min_support=1, alpha=0.0, normalize=True):
    """Sequentially thresholded least squares with column normalization and pruning floor.

    When ``normalize=True`` (primary method), candidate columns of ``X`` and target
    ``y`` are scaled by their training-set root-mean-square (RMS; equivalent to
    sample-size-invariant L2 column scaling) before thresholding so that derivatives,
    harmonics, and polynomial interactions are compared on a dimensionless footing.
    Selected coefficients are transformed back to the original units of ``(X, y)``
    via unregularized least squares on the active support (or rescaling ``y_scale /
    x_scale`` when ``alpha > 0``).  ``normalize=False`` retains unscaled raw STLSQ
    for supplementary sensitivity checks.

    ``min_support`` acts as a pruning floor: if applying a threshold would leave
    fewer than ``min_support`` active terms, that thresholding step is skipped and
    the previous support is retained rather than pruning down to top-k.
    """
    n_f = X.shape[1]
    if normalize:
        x_scale = np.sqrt(np.mean(X ** 2, axis=0))
        x_scale = np.where(x_scale < 1e-12, 1.0, x_scale)
        y_scale = float(np.sqrt(np.mean(y ** 2)))
        if y_scale < 1e-12:
            y_scale = 1.0
        Xw = X / x_scale
        yw = y / y_scale
    else:
        x_scale = np.ones(n_f, dtype=np.float64)
        y_scale = 1.0
        Xw = X
        yw = y

    def _solve(Xs, yy):
        if alpha > 0.0:
            return np.linalg.solve(Xs.T @ Xs + alpha * np.eye(Xs.shape[1]), Xs.T @ yy)
        return np.linalg.lstsq(Xs, yy, rcond=None)[0]

    coef = _solve(Xw, yw)
    for thresh in thresholds:
        support = np.abs(coef) > thresh
        if support.sum() == 0:
            if min_support <= 1:
                return np.zeros(n_f)
            continue
        if support.sum() < min_support:
            continue
        coef_new = np.zeros(n_f)
        coef_new[support] = _solve(Xw[:, support], yw)
        coef = coef_new

    support = np.abs(coef) > 1e-10
    out = np.zeros(n_f)
    if support.sum() > 0:
        if normalize and alpha == 0.0:
            out[support] = _solve(X[:, support], y)
        elif normalize:
            out[support] = coef[support] * (y_scale / x_scale[support])
        else:
            coef[support] = _solve(X[:, support], y)
            out = coef
    return out


def rk4_step_1d(T, t_val, dt_sub, rhs_func):
    """Fourth-order Runge-Kutta step for autonomous single-variable PDE."""
    k1 = rhs_func(T, t_val)
    k2 = rhs_func(T + 0.5 * dt_sub * k1, t_val + 0.5 * dt_sub)
    k3 = rhs_func(T + 0.5 * dt_sub * k2, t_val + 0.5 * dt_sub)
    k4 = rhs_func(T + dt_sub * k3, t_val + dt_sub)
    return T + (dt_sub / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rk4_step_coupled(T, q, t_val, dt_sub, rhs_coupled):
    """Fourth-order Runge-Kutta step for autonomous coupled (T, q) PDE system."""
    k1T, k1q = rhs_coupled(T, q, t_val)
    k2T, k2q = rhs_coupled(T + 0.5 * dt_sub * k1T, q + 0.5 * dt_sub * k1q, t_val + 0.5 * dt_sub)
    k3T, k3q = rhs_coupled(T + 0.5 * dt_sub * k2T, q + 0.5 * dt_sub * k2q, t_val + 0.5 * dt_sub)
    k4T, k4q = rhs_coupled(T + dt_sub * k3T, q + dt_sub * k3q, t_val + dt_sub)
    T_next = T + (dt_sub / 6.0) * (k1T + 2.0 * k2T + 2.0 * k3T + k4T)
    q_next = q + (dt_sub / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
    return T_next, q_next
