"""
Robustness checks on 0.25° block-averaged Carolinas patch:
1. Unconstrained column-normalized strong-form STLSQ (recovers sin only) vs forced k>=2 (selects sin + T^2).
2. Strong-form noise perturbation test (+ N(0, 0.3)).
3. Weak-form (WSINDy) confirmation on total field with exogenous seasonal forcing.
"""

import sys
from pathlib import Path
import numpy as np
from pysindy import SINDy
from pysindy.feature_library import PolynomialLibrary, WeakPDELibrary
from pysindy.optimizers import STLSQ

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common import (
    DATA_PATH,
    DX_NATIVE,
    PATCH_SIZE_025,
    REGIONS,
    compute_singlevar_terms,
    extract_patch,
    load_coarsened_025,
    stlsq,
)

REGION = "carolinas"
TERM_KEYS = [
    "sin", "cos", "T", "T^2", "T_x", "T_y", "T_xx", "T_yy", "T_xy",
    "T*T_x", "T*T_y", "T*T_xx", "T*T_yy", "T*T_xy",
    "T^2*T_x", "T^2*T_y", "T^2*T_xx", "T^2*T_yy", "T^2*T_xy",
]


def strong_form_fit(arr, min_support=1):
    terms = compute_singlevar_terms(arr, dx=DX_NATIVE)
    valid_int = np.zeros_like(arr, dtype=bool)
    valid_int[1:-1, 1:-1, 1:-1] = True
    v_idx = valid_int.ravel()

    X = np.column_stack([terms[k].ravel() for k in TERM_KEYS])[v_idx]
    dT = np.zeros_like(arr)
    dT[1:-1] = (arr[2:] - arr[:-2]) / 2.0
    y = dT.ravel()[v_idx]
    coef = stlsq(X, y, thresholds=(0.2, 0.1, 0.05, 0.02), min_support=min_support)
    yp = X @ coef
    r2 = 1.0 - np.sum((y - yp) ** 2) / np.sum((y - y.mean()) ** 2)
    return coef, float(r2)


def weak_form_check(T, lon, lat):
    nt, ny, nx = T.shape
    s = np.tile(np.sin(2.0 * np.pi * np.arange(nt) / 12.0)[:, None, None], (1, ny, nx))
    u = np.stack([T.transpose(2, 1, 0), s.transpose(2, 1, 0)], axis=-1)
    t = np.arange(nt, dtype=float)
    Xg, Yg, Tg = np.meshgrid(lon, lat, t, indexing="ij")
    grid = np.stack([Xg, Yg, Tg], axis=-1)
    lib = WeakPDELibrary(
        function_library=PolynomialLibrary(degree=1, include_bias=False),
        derivative_order=1,
        spatiotemporal_grid=grid,
        include_interaction=True,
        include_bias=False,
        H_xt=(0.4, 0.4, 12.0),
        K=150,
        p=4,
    )
    m = SINDy(feature_library=lib, optimizer=STLSQ(threshold=0.05, max_iter=10))
    m.fit(u, t=t, feature_names=["T", "s"])
    c = m.coefficients()[0].ravel()
    f = m.get_feature_names()
    return [(nm, float(cv)) for nm, cv in sorted(zip(f, c), key=lambda kv: -abs(kv[1])) if abs(cv) > 1e-10]


def strong_form_fit_trend(arr, min_support=1):
    """Strong-form fit with a normalized linear time-trend term t* (C-20)."""
    terms = compute_singlevar_terms(arr, dx=DX_NATIVE)
    nt, ny, nx = arr.shape
    tt = (np.arange(nt, dtype=np.float64) - (nt - 1) / 2.0) / np.std(np.arange(nt))
    trend = np.tile(tt[:, None, None], (1, ny, nx))
    valid = np.zeros_like(arr, dtype=bool)
    valid[1:-1, 1:-1, 1:-1] = True
    vi = valid.ravel()
    X = np.column_stack([terms[k].ravel() for k in TERM_KEYS] + [trend.ravel()])[vi]
    dT = np.zeros_like(arr)
    dT[1:-1] = (arr[2:] - arr[:-2]) / 2.0
    y = dT.ravel()[vi]
    coef = stlsq(X, y, thresholds=(0.2, 0.1, 0.05, 0.02), min_support=min_support)
    yp = X @ coef
    r2 = 1.0 - np.sum((y - yp) ** 2) / np.sum((y - y.mean()) ** 2)
    return coef, float(r2)


def surrogate_sin_test(arr, n_surr=200, seed=11):
    """Circular-shift and phase-randomized nulls for the sin coefficient (C-21).

    Both nulls keep the amplitude spectrum (so the seasonal cycle survives)
    but destroy its phase alignment with sin(2 pi t / 12).  If the observed
    |a_sin| lies far above these nulls, the harmonic term is not an artefact of
    fitting a flexible library to one realization.
    """
    sin_idx = TERM_KEYS.index("sin")
    a_obs = abs(strong_form_fit(arr)[0][sin_idx])
    nt = arr.shape[0]
    rng = np.random.default_rng(seed)
    a_shift = np.empty(n_surr)
    a_phase = np.empty(n_surr)
    for k in range(n_surr):
        s = int(rng.integers(1, nt))
        a_shift[k] = abs(strong_form_fit(np.roll(arr, s, axis=0))[0][sin_idx])
        F = np.fft.rfft(arr, axis=0)
        ph = np.exp(2j * np.pi * rng.random(F.shape))
        ph[0] = 1.0 + 0.0j
        if nt % 2 == 0:
            ph[-1] = np.sign(np.real(ph[-1])) + 0.0j
        sur = np.fft.irfft(F * ph, n=nt, axis=0)
        sur = (sur - sur.mean()) / sur.std()
        a_phase[k] = abs(strong_form_fit(sur)[0][sin_idx])
    return a_obs, a_shift, a_phase


if __name__ == "__main__":
    print("=" * 60)
    print("Robustness checks (0.25° Carolinas patch)")
    print("=" * 60)

    ds = load_coarsened_025(DATA_PATH)
    patch = extract_patch(ds, REGION, patch_size=PATCH_SIZE_025)
    arr = patch["t2m"].values.astype(np.float64)
    lon, lat = patch.lon.values, patch.lat.values
    T = (arr - arr.mean()) / arr.std()
    ds.close()

    for ms in [1, 2]:
        coef, r2 = strong_form_fit(T, min_support=ms)
        sel = {k: round(float(c), 4) for k, c in zip(TERM_KEYS, coef) if abs(c) > 1e-10}
        print(f"[1] Strong-form clean (k>={ms}):   R2={r2:.4f}  terms={sel}")

    np.random.seed(7)
    noisy = T + np.random.randn(*T.shape) * 0.3
    coef_n, r2_n = strong_form_fit(noisy, min_support=1)
    sel_n = {k: round(float(c), 4) for k, c in zip(TERM_KEYS, coef_n) if abs(c) > 1e-10}
    print(f"[2] Strong-form + N(0, 0.3):      R2={r2_n:.4f}  terms={sel_n}")

    print("\n[3] Weak-form (WSINDy, STLSQ threshold=0.05) on total field + exogenous sin:")
    for name, c in weak_form_check(T, lon, lat):
        print(f"      {name:30s} {c:+.4f}")

    # ------------------------------------------------------------------ #
    # C-20 and C-21 across the three regimes
    # ------------------------------------------------------------------ #
    ds2 = load_coarsened_025(DATA_PATH)

    print("\n[4] C-20 Linear-trend check: t* added to the 19-term library")
    print(f"  {'region':<11s}{'a_sin base':>12s}{'a_sin +t*':>11s}{'t* coef':>10s}"
          f"{'R2 base':>9s}{'R2 +t*':>8s}  t* kept")
    for rk in REGIONS:
        p = extract_patch(ds2, rk, patch_size=PATCH_SIZE_025)
        a = p["t2m"].values.astype(np.float64)
        z = (a - a.mean()) / a.std()
        c0, r20 = strong_form_fit(z)
        c1, r21 = strong_form_fit_trend(z)
        t_coef = float(c1[len(TERM_KEYS)])
        print(f"  {rk:<11s}{float(c0[0]):>+12.4f}{float(c1[0]):>+11.4f}{t_coef:>+10.4f}"
              f"{r20:>9.4f}{r21:>8.4f}  {'yes' if abs(t_coef) > 1e-10 else 'no'}")

    print("\n[5] C-21 Surrogate control for sin(2*pi*t/12), 200 surrogates each")
    print(f"  {'region':<11s}{'a_sin':>8s}{'shift p95':>11s}{'phase p95':>11s}"
          f"{'p(shift)':>10s}{'p(phase)':>10s}")
    for rk in REGIONS:
        p = extract_patch(ds2, rk, patch_size=PATCH_SIZE_025)
        a = p["t2m"].values.astype(np.float64)
        z = (a - a.mean()) / a.std()
        a_obs, a_sh, a_ph = surrogate_sin_test(z)
        p_sh = float(np.mean(a_sh >= a_obs))
        p_ph = float(np.mean(a_ph >= a_obs))
        f_sh = "<0.005" if p_sh <= 0.0 else f"{p_sh:.3f}"
        f_ph = "<0.005" if p_ph <= 0.0 else f"{p_ph:.3f}"
        print(f"  {rk:<11s}{a_obs:>8.4f}{np.percentile(a_sh, 95):>11.4f}"
              f"{np.percentile(a_ph, 95):>11.4f}{f_sh:>10s}{f_ph:>10s}")
    print("  Note: a circular shift keeps the seasonal harmonic and the power")
    print("  spectrum, so the shift null has little power and only shows that")
    print("  the amplitude survives a phase offset.  The phase-randomized null")
    print("  destroys the seasonal cycle, so it is the informative control.")
    ds2.close()
    print("\nDone!")
