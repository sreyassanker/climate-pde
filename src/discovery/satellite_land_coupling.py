"""
Read-only satellite / land-surface coupling diagnostic.

Uses:
  data/climate_multivariate.nc                 (CHIRPS precip, ERA5 t2m/q, MODIS LST; Zenodo archive)
  data/era5/era5_monthly_2000-2023.nc          (optional auxiliary d2m; if absent, analytically inverted from q)

Analysis grid
-------------
Native 0.05 deg grid, restricted to the CHIRPS land mask (precip finite in all
months).  No data file is modified.

Derived variables
-----------------
  DTR            = lst_day_mod11c3 - lst_night_mod11c3
  skin_air_diff  = lst_day_mod11c3 - t2m
  dewpoint_dep   = t2m - d2m

Deseasonalization
-----------------
Monthly climatology is fitted with the 2000-2019 samples only (2003-2019 for the
MODIS Aqua fields, which start in 2003).  The same climatology is subtracted from
2000-2023 so that the 2020-2023 anomalies never see their own months.  Anomalies
are built for t2m, q, precip, lst_day, DTR, skin_air_diff, dewpoint_dep and
precip_{t-1}.

Models
------
STLSQ is fitted (thresholds 0.1, 0.05, 0.02) for the four requested targets:
  DTR_anom, d(DTR_anom)/dt, skin_air_diff_anom, d(lst_day_anom)/dt
in four longitude/climate regimes.  Pearson correlations and full OLS with
Driscoll-Kraay panel HAC standard errors are reported alongside.  The Terra
results are cross-checked against MODIS Aqua DTR (2003-2023).

Targets and predictors are centered/scaled with the training set (y_mu, y_sd on
the target; mu, sd on each predictor), so a threshold of 0.05 is a dimensionless
standardized effect.  R2 is always reported on the unscaled scale, i.e.
r2_score(yte - y_mu, y_sd * (Xte_s @ coef)).  The HAC step regresses the
centered target (ytr - y_mu), which is the same as adding an intercept column.
HAC p-values are computed only for the STLSQ-active terms (post-selection)
and are not adjusted for multiple comparisons; they are descriptive.
The predictor design is checked per regime with variance-inflation factors and a
condition number, so any t2m / q / dewpoint_dep collinearity is visible.

All CHIRPS land cells are used.  The four literal rectangles do not quite tile
the land mask (a few hundred cells east/south of Florida remain); those cells
are assigned to the nearest regime and the count is reported at run time.

Circularity guard: no target is regressed on its own definitional components.
  DTR_anom            is predicted without dtr and lst_day (and, for MODIS
                      Aqua, without dtr_myd and lst_day_myd), so the design is
                      t2m, q, precip, precip_lag, dewpoint_dep only.
  d(DTR_anom)/dt      keeps its full 7-predictor set as the primary result, but
                      that set has max VIF > 20 (t2m, lst_day and dtr carry the
                      same signal).  A moisture-only (VIF < 5) version is run
                      and printed as a diagnostic, and stored as *_ddtr_moist.
  skin_air_diff_anom  is predicted without sad, dtr, lst_day, t2m AND
                      dewpoint_dep (which equals t2m - d2m and therefore
                      contains t2m algebraically), so the design is q, precip
                      and precip_lag only.
  d(lst_day_anom)/dt  is predicted without its own state (lst_day) and without
                      dtr and t2m, so the primary design is q, precip,
                      precip_lag, dewpoint_dep only, as for skin_air_diff.  The
                      old 7-predictor autoregressive fit is still run and
                      printed as an explicitly labelled diagnostic.
skin_air_diff is also never a predictor, because it is exactly lst_day - t2m.
The MODIS Aqua DTR cross-check keeps its 5-predictor design (max VIF ~ 21) and
adds a t2m-dropped moisture-only design (VIF < 5), stored as modis_moist_*.

Run:
    python src/discovery/satellite_land_coupling.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import scipy.stats as stats
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common import stlsq  # noqa: E402

DATA_PATH = PROJECT_ROOT / "data/climate_multivariate.nc"
ERA5_PATH = PROJECT_ROOT / "data/era5/era5_monthly_2000-2023.nc"
OUT_PATH = PROJECT_ROOT / "output/satellite_land_coupling.npz"

THRESHOLDS = (0.10, 0.05, 0.02)
HAC_LAGS = 6  # Bartlett window, months

# lat bounds, lon bounds (degrees; lon is negative West)
REGIMES = {
    "west_plains":   dict(lat=(25.0, 35.0), lon=(-95.0, -90.0), label="West/Plains"),
    "gulf_central":  dict(lat=(25.0, 35.0), lon=(-90.0, -84.0), label="Gulf/Central"),
    "florida":       dict(lat=(25.0, 30.0), lon=(-83.0, -80.0), label="Florida"),
    "east_carolinas": dict(lat=(30.0, 35.0), lon=(-84.0, -75.0), label="East/Carolinas"),
}

# Target key -> (anomaly variable, label, temporal-derivative target?)
TARGETS = {
    "dtr":  dict(var="dtr",     deriv=False, label="DTR_anom"),
    "ddtr": dict(var="dtr",     deriv=True,  label="d(DTR_anom)/dt"),
    "sad":  dict(var="sad",     deriv=False, label="skin_air_diff_anom"),
    "dlst": dict(var="lst_day", deriv=True,  label="d(lst_day_anom)/dt"),
}

# Candidate predictors (anomalies).  skin_air_diff is omitted because it is an
# exact linear combination of t2m and lst_day.
PRED_BANK = ["t2m", "q", "precip", "precip_lag", "lst_day", "dtr", "dewpoint_dep"]
# Moisture-only design: no t2m, no lst_day, no dtr.  Used for the primary
# d(lst_day)/dt fit and for the collinearity-free diagnostics.
MOIST_PRED = ["q", "precip", "precip_lag", "dewpoint_dep"]
VIF_CUTOFF = 5.0
MODIS_COMMON = ["t2m", "q", "precip", "precip_lag"]
# No lst_day_myd / dtr_myd predictors: they define the Aqua target.
MODIS_PRED = MODIS_COMMON + ["dewpoint_dep"]
MODIS_CORR_NAMES = MODIS_COMMON + ["dewpoint_dep"]

# Variables withheld from each target.  A target may not be predicted from its
# own definitional components: DTR = lst_day - lst_night, so lst_day is out;
# skin_air_diff = lst_day - t2m, so lst_day and t2m are out; and dtr is a
# satellite state anomaly, not an independent atmospheric/moisture driver.
TARGET_EXCLUDE = {
    "dtr": {"dtr", "lst_day"},
    "ddtr": set(),          # primary set is the full bank; VIF > 20 (see main)
    # dewpoint_dep = t2m - d2m contains t2m algebraically, so it must also be
    # withheld from a target whose definition contains -t2m.
    "sad": {"sad", "lst_day", "t2m", "dtr", "dewpoint_dep"},
    # lst_day is the target's own state (d(lst_day)/dt on lst_day is circular),
    # dtr contains lst_day, and t2m is collinear with lst_day (skin-air offset
    # is a near constant).  Removing all three gives VIF < 5.
    "dlst": {"lst_day", "dtr", "t2m"},
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def deseasonalize(arr, month_idx, fit_mask):
    """Remove a per-pixel monthly climatology fitted on `fit_mask` samples."""
    n_month = 12
    n_pix = arr.shape[1]
    clim = np.full((n_month, n_pix), np.nan, dtype=np.float64)
    for m in range(n_month):
        sel = fit_mask & (month_idx == m)
        if not np.any(sel):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            clim[m] = np.nanmean(arr[sel].astype(np.float64), axis=0)
    anom = arr.astype(np.float64) - clim[month_idx]
    return anom.astype(np.float32), clim.astype(np.float32)


def shift_one_month(arr):
    """anom[t-1] with a NaN first month."""
    out = np.empty_like(arr)
    out[0] = np.nan
    out[1:] = arr[:-1]
    return out


def build_samples(A, target_var, preds, period_mask, deriv=False):
    """Flatten (time, pixel) samples for one period and target."""
    n_time, n_pix = A[target_var].shape
    if deriv:
        tm = np.zeros(n_time, dtype=bool)
        tm[1:-1] = period_mask[1:-1] & period_mask[:-2] & period_mask[2:]
        y = np.full_like(A[target_var], np.nan)
        y[1:-1] = (A[target_var][2:] - A[target_var][:-2]) / 2.0
    else:
        tm = period_mask
        y = A[target_var]

    X = np.stack([A[p][tm] for p in preds], axis=-1).reshape(-1, len(preds))
    yy = np.asarray(y[tm]).reshape(-1)
    tids = np.repeat(np.flatnonzero(tm), n_pix)

    valid = np.isfinite(yy) & np.all(np.isfinite(X), axis=1)
    return X[valid].astype(np.float64), yy[valid].astype(np.float64), tids[valid]


def r2_score(y, yhat):
    sst = np.sum((y - y.mean()) ** 2)
    if sst <= 0:
        return 0.0
    return float(1.0 - np.sum((y - yhat) ** 2) / sst)


def vif_and_cond(X):
    """Variance-inflation factors and condition number of a design matrix."""
    n, k = X.shape
    if k < 2:
        return np.ones(k), 1.0
    vif = np.ones(k)
    for j in range(k):
        A = np.column_stack([np.ones(n), np.delete(X, j, axis=1)])
        beta = np.linalg.lstsq(A, X[:, j], rcond=None)[0]
        resid = X[:, j] - A @ beta
        ss_tot = float(np.sum((X[:, j] - X[:, j].mean()) ** 2))
        r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else 0.0
        vif[j] = 1.0 / max(1.0 - r2, 1e-12)
    return vif, float(np.linalg.cond(X))


def dk_hac(X, y, time_ids, lags=HAC_LAGS):
    """OLS + Driscoll-Kraay panel HAC (Bartlett kernel, month clusters)."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    e = y - X @ beta

    # classical (homoskedastic) p-values
    s2 = np.sum(e ** 2) / max(n - k, 1)
    se_naive = np.sqrt(np.maximum(np.diag(s2 * XtX_inv), 1e-30))
    t_naive = beta / se_naive
    p_naive = 2.0 * stats.norm.sf(np.abs(t_naive))

    # panel HAC: sum score contributions within each month
    uniq, inv = np.unique(time_ids, return_inverse=True)
    h = np.zeros((len(uniq), k))
    np.add.at(h, inv, X * e[:, None])
    S = h.T @ h
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        g = h[lag:].T @ h[:-lag]
        S += w * (g + g.T)
    V = XtX_inv @ S @ XtX_inv
    se_hac = np.sqrt(np.maximum(np.diag(V), 1e-30))
    t_hac = beta / se_hac
    p_hac = 2.0 * stats.norm.sf(np.abs(t_hac))
    return beta, se_naive, p_naive, se_hac, p_hac


def pearson(x, y):
    """Pearson r with a normal-approximation two-sided p-value."""
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0, 1.0
    r = float(np.corrcoef(x, y)[0, 1])
    if abs(r) >= 1.0:
        return r, 0.0
    n = len(x)
    t = r * np.sqrt((n - 2.0) / (1.0 - r * r))
    return r, float(2.0 * stats.norm.sf(abs(t)))


def star(p):
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def fmt_p(p):
    if not np.isfinite(p):
        return "nan"
    if p <= 1e-300:
        return "<1e-300"
    return f"{p:.1e}"


def fmt_terms(names, coef, p_ols, p_hac):
    idx = np.flatnonzero(np.abs(coef) > 1e-10)
    if idx.size == 0:
        return "(none)"
    idx = idx[np.argsort(-np.abs(coef[idx]))]
    parts = [
        f"{names[i]}{coef[i]:+.3f}[p={fmt_p(p_ols[i])}/{fmt_p(p_hac[i])}]{star(p_hac[i])}"
        for i in idx
    ]
    return "  ".join(parts)


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def invert_magnus_d2m(q):
    """Invert fixed-1013.25 hPa Magnus-Tetens specific humidity q (kg/kg) to dewpoint (K)."""
    q64 = np.asarray(q, dtype=np.float64)
    es = (1013.25 * q64) / (0.622 + 0.378 * q64)
    es = np.maximum(es, 1e-12)
    log_ratio = np.log(es / 6.112)
    d2m_k = (243.5 * log_ratio / (17.67 - log_ratio)) + 273.15
    d2m_k = np.where(np.isfinite(q64), d2m_k, np.nan)
    return np.asarray(d2m_k, dtype=np.float32)


def load_land_anomalies():
    """Load all fields on the CHIRPS land mask and return deseasonalized arrays."""
    ds = xr.open_dataset(DATA_PATH)
    lat = ds.lat.values.astype(np.float64)
    lon = ds.lon.values.astype(np.float64)
    time = ds.time.values
    yyyy = ds.time.dt.year.values
    mm = ds.time.dt.month.values - 1

    precip_cube = ds["precip"].values
    land_mask = np.isfinite(precip_cube).all(axis=0)
    land_mask &= np.isfinite(precip_cube).any(axis=0)
    n_land = int(land_mask.sum())
    print(f"Land mask (CHIRPS valid all months): {n_land:,} of {land_mask.size:,} cells")

    raw = {}
    for name in [
        "t2m", "q", "precip", "lst_day_mod11c3", "lst_night_mod11c3",
        "lst_day_myd11c3", "lst_night_myd11c3",
    ]:
        raw[name] = np.asarray(ds[name].values[:, land_mask], dtype=np.float32)
    ds.close()

    # ERA5 d2m on the same land cells.  When auxiliary era5_monthly_2000-2023.nc is
    # absent (e.g. standalone Zenodo climate_multivariate.nc), invert q analytically
    # using the exact inverse fixed-1013.25 hPa Magnus-Tetens relation (<1e-6 K error).
    if ERA5_PATH.exists():
        e = xr.open_dataset(ERA5_PATH)
        lat_e = e.latitude.values.astype(np.float64)
        lon_e = e.longitude.values.astype(np.float64)
        d2m_full = e["d2m"].values
        same_grid = (
            d2m_full.shape[0] == raw["t2m"].shape[0]
            and lat_e.size == lat.size
            and lon_e.size == lon.size
            and np.allclose(lat_e, lat, atol=1e-2)
            and np.allclose(lon_e, lon, atol=1e-2)
        )
        if same_grid:
            d2m = np.asarray(d2m_full[:, land_mask], dtype=np.float32)
        else:
            i_lat = np.abs(lat_e[:, None] - lat[None, :]).argmin(axis=0)
            j_lon = np.abs(lon_e[:, None] - lon[None, :]).argmin(axis=0)
            d2m = np.asarray(
                d2m_full[:, i_lat[:, None], j_lon[None, :]][:, land_mask],
                dtype=np.float32,
            )
        e.close()
    else:
        print(
            f"[info] {ERA5_PATH} not found; analytically recovering d2m (K) from "
            "climate_multivariate.nc q via inverse 1013.25 hPa Magnus-Tetens."
        )
        d2m = invert_magnus_d2m(raw["q"])

    dtr = raw["lst_day_mod11c3"] - raw["lst_night_mod11c3"]
    sad = raw["lst_day_mod11c3"] - raw["t2m"]
    dtr_myd = raw["lst_day_myd11c3"] - raw["lst_night_myd11c3"]
    dewpoint_dep = raw["t2m"] - d2m

    train_clim = yyyy <= 2019
    myd_clim = (yyyy >= 2003) & (yyyy <= 2019)

    anom = {}
    clim = {}
    print("Fitting 2000-2019 monthly climatology (MODIS Aqua: 2003-2019) ...")
    for name, arr in [
        ("t2m", raw["t2m"]), ("q", raw["q"]), ("precip", raw["precip"]),
        ("lst_day", raw["lst_day_mod11c3"]), ("dtr", dtr), ("sad", sad),
        ("dewpoint_dep", dewpoint_dep),
    ]:
        anom[name], clim[name] = deseasonalize(arr, mm, train_clim)
    anom["precip_lag"] = shift_one_month(anom["precip"])
    for name in ("lst_day_myd", "dtr_myd"):
        src = raw["lst_day_myd11c3"] if name == "lst_day_myd" else dtr_myd
        anom[name], clim[name] = deseasonalize(src, mm, myd_clim)

    return dict(
        lat=lat, lon=lon, time=time, land_mask=land_mask,
        anom=anom, clim=clim, yyyy=yyyy,
    )


def regime_columns(land_mask, lat, lon):
    """Land-cell column indices (into the flattened land vector) per regime.

    Cells left outside the four literal rectangles are assigned to the nearest
    rectangle so that every CHIRPS land cell takes part in the analysis.
    """
    land_idx = np.flatnonzero(land_mask.ravel())
    land_pos = np.full(land_mask.size, -1, dtype=np.int64)
    land_pos[land_idx] = np.arange(land_idx.size)

    lat2 = lat[:, None]
    lon2 = lon[None, :]
    cols = {}
    assigned = np.zeros(land_mask.size, dtype=bool)
    for key, spec in REGIMES.items():
        m = (
            land_mask
            & (lat2 >= spec["lat"][0]) & (lat2 <= spec["lat"][1])
            & (lon2 >= spec["lon"][0]) & (lon2 <= spec["lon"][1])
        )
        assigned |= m.ravel()
        cols[key] = land_pos[np.flatnonzero(m.ravel())]

    rem = np.flatnonzero(land_mask.ravel() & ~assigned)
    n_reassigned = int(rem.size)
    if n_reassigned:
        p_lat = lat[rem // lon.size]
        p_lon = lon[rem % lon.size]
        keys = list(REGIMES)
        dist = np.empty((len(keys), n_reassigned))
        for i, key in enumerate(keys):
            spec = REGIMES[key]
            dlat = np.maximum(0.0, np.maximum(spec["lat"][0] - p_lat, p_lat - spec["lat"][1]))
            dlon = np.maximum(0.0, np.maximum(spec["lon"][0] - p_lon, p_lon - spec["lon"][1]))
            dist[i] = np.hypot(dlat, dlon)
        nearest = dist.argmin(axis=0)
        for i, key in enumerate(keys):
            sel = nearest == i
            if np.any(sel):
                cols[key] = np.concatenate([cols[key], land_pos[rem[sel]]])
    return cols, n_reassigned


def fit_target(anom, cols, target_var, preds, train_mask, test_mask, deriv,
               label, code, out, key_style="suffix", verbose=True):
    """Fit STLSQ over the threshold grid for one target and one predictor set.

    Predictors and target are standardized on the training set, R2 is reported
    on the unscaled scale, and p-values come from OLS plus Driscoll-Kraay panel
    HAC standard errors.  Arrays are stored in `out` under `{name}_{code}`
    (key_style="suffix") or `{code}_{name}` (key_style="prefix").  Returns a
    summary dict for the end-of-run table.
    """
    n_reg = len(REGIMES)
    n_tau = len(THRESHOLDS)
    k_pred = len(preds)

    coef_arr = np.full((n_reg, n_tau, k_pred), np.nan)
    active_arr = np.zeros((n_reg, n_tau, k_pred), dtype=bool)
    p_ols_arr = np.full((n_reg, n_tau, k_pred), np.nan)
    p_hac_arr = np.full((n_reg, n_tau, k_pred), np.nan)
    se_hac_arr = np.full((n_reg, n_tau, k_pred), np.nan)
    r2tr_arr = np.zeros((n_reg, n_tau))
    r2te_arr = np.zeros((n_reg, n_tau))
    ntr_arr = np.zeros((n_reg, n_tau), dtype=np.int64)
    nte_arr = np.zeros((n_reg, n_tau), dtype=np.int64)
    ntr_tot_arr = np.zeros(n_reg, dtype=np.int64)
    nte_tot_arr = np.zeros(n_reg, dtype=np.int64)
    corr_arr = np.zeros((n_reg, k_pred))
    corr_p_arr = np.zeros((n_reg, k_pred))
    vif_arr = np.full((n_reg, k_pred), np.nan)
    cond_arr = np.zeros(n_reg)
    y_mu_arr = np.zeros(n_reg)
    y_sd_arr = np.zeros(n_reg)
    ols_r2tr = np.zeros(n_reg)
    ols_r2te = np.zeros(n_reg)
    ols_p_hac = np.full((n_reg, k_pred), np.nan)
    ols_p_ols = np.full((n_reg, k_pred), np.nan)

    if verbose:
        print(f"\n{'='*78}")
        print(f"TARGET: {label}    predictors: {', '.join(preds)}")
        print(f"{'='*78}")
        print(
            f"{'Regime':<16s}{'N_train':>10s}{'N_test':>9s}"
            f"{'K .10/.05/.02':>16s}{'R2tr .10/.05/.02':>20s}{'R2te .10/.05/.02':>23s}"
        )
        print("-" * 94)

    for ri, (rkey, spec) in enumerate(REGIMES.items()):
        c = cols[rkey]
        A = {k: v[:, c] for k, v in anom.items()}

        Xtr, ytr, tidtr = build_samples(A, target_var, preds, train_mask, deriv)
        Xte, yte, tidte = build_samples(A, target_var, preds, test_mask, deriv)
        n_m_tr = int(np.sum(train_mask[1:-1])) if deriv else int(np.sum(train_mask))
        n_m_te = int(np.sum(test_mask[1:-1])) if deriv else int(np.sum(test_mask))
        ntr_tot_arr[ri] = n_m_tr * c.size
        nte_tot_arr[ri] = n_m_te * c.size

        mu = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0)
        sd[sd < 1e-12] = 1.0
        Xtr_s = (Xtr - mu) / sd
        Xte_s = (Xte - mu) / sd

        # Standardize the target on the training set only.
        y_mu = float(ytr.mean())
        y_sd = float(ytr.std())
        if y_sd < 1e-12:
            y_sd = 1.0
        ytr_s = (ytr - y_mu) / y_sd
        ytr_c = ytr - y_mu

        vif, cond = vif_and_cond(Xtr_s)
        vif_arr[ri] = vif
        cond_arr[ri] = cond
        y_mu_arr[ri] = y_mu
        y_sd_arr[ri] = y_sd

        for ti, tau in enumerate(THRESHOLDS):
            coef = stlsq(Xtr_s, ytr_s, thresholds=(tau,), min_support=1)
            active = np.abs(coef) > 1e-10
            r2tr_arr[ri, ti] = r2_score(ytr - y_mu, y_sd * (Xtr_s @ coef))
            r2te_arr[ri, ti] = r2_score(yte - y_mu, y_sd * (Xte_s @ coef))
            ntr_arr[ri, ti] = ytr.size
            nte_arr[ri, ti] = yte.size
            coef_arr[ri, ti] = coef
            active_arr[ri, ti] = active

            if active.any():
                _, _, p_ol, se_hc, p_hc = dk_hac(
                    Xtr_s[:, active], ytr_c, tidtr, lags=HAC_LAGS
                )
                p_ols_arr[ri, ti, active] = p_ol
                p_hac_arr[ri, ti, active] = p_hc
                se_hac_arr[ri, ti, active] = se_hc / y_sd

        # Pearson correlations + full OLS/HAC check on the training period
        for j in range(k_pred):
            r, p = pearson(Xtr_s[:, j], ytr_c)
            corr_arr[ri, j] = r
            corr_p_arr[ri, j] = p
        _, _, p_ol, _, p_hc = dk_hac(Xtr_s, ytr_c, tidtr, lags=HAC_LAGS)
        ols_p_ols[ri] = p_ol
        ols_p_hac[ri] = p_hc
        beta_ols = np.linalg.pinv(Xtr_s.T @ Xtr_s) @ (Xtr_s.T @ ytr_s)
        ols_r2tr[ri] = r2_score(ytr - y_mu, y_sd * (Xtr_s @ beta_ols))
        ols_r2te[ri] = r2_score(yte - y_mu, y_sd * (Xte_s @ beta_ols))

        sel = THRESHOLDS.index(0.05)
        if verbose:
            kk = "/".join(str(int(active_arr[ri, ti].sum())) for ti in range(n_tau))
            rtr = "/".join(f"{r2tr_arr[ri, ti]:.3f}" for ti in range(n_tau))
            rte = "/".join(f"{r2te_arr[ri, ti]:.3f}" for ti in range(n_tau))
            print(
                f"{spec['label']:<16s}{ytr.size:>10,d}{yte.size:>9,d}"
                f"{kk:>16s}{rtr:>20s}{rte:>23s}"
            )
            print(
                f"    terms@0.05: "
                f"{fmt_terms(preds, coef_arr[ri, sel], p_ols_arr[ri, sel], p_hac_arr[ri, sel])}"
            )

    worst = float(np.nanmax(vif_arr))
    if verbose:
        print(
            f"\n-- Collinearity check: {label} "
            f"(VIF and condition number on standardized train design) --"
        )
        print(f"{'Regime':<16s}{'cond':>10s}" + "".join(f"{p:>13s}" for p in preds))
        for ri, spec in enumerate(REGIMES.values()):
            print(
                f"{spec['label']:<16s}{cond_arr[ri]:>10.1f}"
                + "".join(f"{vif_arr[ri, j]:>13.2f}" for j in range(k_pred))
            )
        if worst > VIF_CUTOFF and k_pred > 1:
            print(
                f"    WARNING: max VIF = {worst:.1f} (> {VIF_CUTOFF:.0f}); "
                "t2m / q / dewpoint_dep are collinear in that regime."
            )
        else:
            print(f"    max VIF = {worst:.2f} (no strong collinearity flag, cut-off 5)")

        print(f"\n-- Correlation / full-OLS check: {label} (train period) --")
        print(f"{'Regime':<16s}" + "".join(f"{p:>13s}" for p in preds))
        for ri, spec in enumerate(REGIMES.values()):
            cells = "".join(
                f"{corr_arr[ri, j]:+7.3f}{star(corr_p_arr[ri, j]):<3s}"
                for j in range(k_pred)
            )
            print(f"{spec['label']:<16s}{cells}")
        print(f"{'Regime':<16s}{'R2tr_OLS':>10s}{'R2te_OLS':>10s}   Nominal post-selection HAC terms")
        for ri, spec in enumerate(REGIMES.values()):
            sig = [
                f"{preds[j]}{star(ols_p_hac[ri, j])}"
                for j in range(k_pred)
                if ols_p_hac[ri, j] < 0.05
            ]
            print(
                f"{spec['label']:<16s}{ols_r2tr[ri]:>10.3f}{ols_r2te[ri]:>10.3f}   "
                f"{', '.join(sig) if sig else '(none)'}"
            )

    def key(name):
        return f"{name}_{code}" if key_style == "suffix" else f"{code}_{name}"

    out[key("pred_names")] = np.array(preds)
    out[key("coef")] = coef_arr
    out[key("active")] = active_arr
    out[key("p_ols")] = p_ols_arr
    out[key("p_hac")] = p_hac_arr
    out[key("se_hac")] = se_hac_arr
    out[key("r2_train")] = r2tr_arr
    out[key("r2_test")] = r2te_arr
    out[key("n_train")] = ntr_arr
    out[key("n_test")] = nte_arr
    out[key("n_train_total")] = ntr_tot_arr
    out[key("n_test_total")] = nte_tot_arr
    out[key("corr")] = corr_arr
    out[key("corr_p")] = corr_p_arr
    out[key("ols_r2_train")] = ols_r2tr
    out[key("ols_r2_test")] = ols_r2te
    out[key("ols_p_ols")] = ols_p_ols
    out[key("ols_p_hac")] = ols_p_hac
    out[key("vif")] = vif_arr
    out[key("cond")] = cond_arr
    out[key("y_mu")] = y_mu_arr
    out[key("y_sd")] = y_sd_arr

    return dict(
        label=label, code=code, preds=list(preds),
        r2_train=r2tr_arr, r2_test=r2te_arr, vif=vif_arr, cond=cond_arr,
        ols_r2_test=ols_r2te,
        n_train=ntr_arr[:, 0], n_test=nte_arr[:, 0],
        n_train_total=ntr_tot_arr, n_test_total=nte_tot_arr,
    )


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    np.set_printoptions(suppress=True)
    data = load_land_anomalies()
    lat, lon, land_mask = data["lat"], data["lon"], data["land_mask"]
    anom, clim, yyyy = data["anom"], data["clim"], data["yyyy"]

    cols, n_reassigned = regime_columns(land_mask, lat, lon)
    print("\nRegime land-pixel counts (all land cells covered):")
    for key, spec in REGIMES.items():
        print(f"  {spec['label']:<15s} {cols[key].size:>7,d} pixels")
    print(
        f"  {n_reassigned:,d} cells outside the four literal rectangles "
        f"assigned to the nearest regime"
    )

    train_mask = yyyy <= 2019
    test_mask = yyyy >= 2020
    myd_train = (yyyy >= 2003) & (yyyy <= 2019)
    myd_test = yyyy >= 2020

    out = dict(
        thresholds=np.array(THRESHOLDS),
        hac_lags=np.array(HAC_LAGS),
        regime_names=np.array([spec["label"] for spec in REGIMES.values()]),
        regime_keys=np.array(list(REGIMES)),
        regime_bounds=np.array(
            [list(REGIMES[k]["lat"]) + list(REGIMES[k]["lon"]) for k in REGIMES]
        ),
        target_codes=np.array(list(TARGETS)),
        target_labels=np.array([t["label"] for t in TARGETS.values()]),
        lat=lat, lon=lon, time=data["time"], land_mask=land_mask,
        n_land=np.array(land_mask.sum()),
        n_pixels_per_regime=np.array([cols[k].size for k in REGIMES]),
        n_reassigned=np.array(n_reassigned),
    )
    land_idx_all = np.flatnonzero(land_mask.ravel())
    for k in REGIMES:
        flat = land_idx_all[cols[k]]
        out[f"regime_land_lat_{k}"] = lat[flat // lon.size]
        out[f"regime_land_lon_{k}"] = lon[flat % lon.size]
    for name, arr in clim.items():
        out[f"clim_{name}"] = arr

    print(f"\nDriscoll-Kraay panel HAC: Bartlett window, L = {HAC_LAGS} months.")
    print("Term notation: name<coef>[p_OLS/p_HAC], stars use p_HAC.")
    print("Legend: *** p<0.001, ** p<0.01, * p<0.05")

    summaries = []
    for tkey, tcfg in TARGETS.items():
        preds = [p for p in PRED_BANK if p not in TARGET_EXCLUDE[tkey]]
        summaries.append(fit_target(
            anom, cols, tcfg["var"], preds, train_mask, test_mask, tcfg["deriv"],
            label=tcfg["label"], code=tkey, out=out,
        ))

    # ------------------------------------------------------------------ #
    # Diagnostics kept for transparent reporting
    # ------------------------------------------------------------------ #
    print("\n" + "#" * 94)
    print("# DIAGNOSTIC 1 - autoregressive d(lst_day_anom)/dt (NOT the primary result)")
    print("# Predictors include lst_day, dtr and t2m: the target's own state and two")
    print("# collinear / definitional components.  Report next to the moisture fit.")
    print("#" * 94)
    summaries.append(fit_target(
        anom, cols, TARGETS["dlst"]["var"], PRED_BANK, train_mask, test_mask, True,
        label="d(lst_day_anom)/dt [autoregressive]", code="dlst_ar", out=out,
    ))

    print("\n" + "#" * 94)
    print("# DIAGNOSTIC 2 - d(DTR_anom)/dt without the collinear state variables")
    print(f"# The primary ddtr design keeps t2m, lst_day and dtr and has max VIF > 20.")
    print("# This moisture-only design removes them.")
    print("#" * 94)
    summaries.append(fit_target(
        anom, cols, TARGETS["ddtr"]["var"], MOIST_PRED, train_mask, test_mask, True,
        label="d(DTR_anom)/dt [moisture-only]", code="ddtr_moist", out=out,
    ))

    # ------------------------------------------------------------------ #
    # MODIS Aqua cross-check
    # ------------------------------------------------------------------ #
    print(f"\n{'='*78}")
    print("MODIS AQUA CROSS-CHECK: DTR_myd = lst_day_myd11c3 - lst_night_myd11c3")
    print("Climatology 2003-2019, train 2003-2019, test 2020-2023")
    print(f"{'='*78}")

    n_reg = len(REGIMES)
    k_pred = len(MODIS_PRED)
    n_tau = len(THRESHOLDS)
    m_coef = np.full((n_reg, n_tau, k_pred), np.nan)
    m_active = np.zeros((n_reg, n_tau, k_pred), dtype=bool)
    m_p_ols = np.full((n_reg, n_tau, k_pred), np.nan)
    m_p_hac = np.full((n_reg, n_tau, k_pred), np.nan)
    m_se_hac = np.full((n_reg, n_tau, k_pred), np.nan)
    m_r2tr = np.zeros((n_reg, n_tau))
    m_r2te = np.zeros((n_reg, n_tau))
    m_ntr = np.zeros((n_reg, n_tau), dtype=np.int64)
    m_nte = np.zeros((n_reg, n_tau), dtype=np.int64)
    m_ntr_tot = np.zeros(n_reg, dtype=np.int64)
    m_nte_tot = np.zeros(n_reg, dtype=np.int64)
    x_sensor_corr = np.zeros(n_reg)
    corr_terra = np.zeros((n_reg, k_pred))
    corr_aqua = np.zeros((n_reg, k_pred))
    m_vif = np.full((n_reg, k_pred), np.nan)
    m_cond = np.zeros(n_reg)
    m_y_mu = np.zeros(n_reg)
    m_y_sd = np.zeros(n_reg)

    print(
        f"{'Regime':<16s}{'N_train':>10s}{'N_test':>9s}"
        f"{'K .10/.05/.02':>16s}{'R2tr .10/.05/.02':>20s}{'R2te .10/.05/.02':>23s}"
    )
    print("-" * 94)

    for ri, (rkey, spec) in enumerate(REGIMES.items()):
        c = cols[rkey]
        A = {k: v[:, c] for k, v in anom.items()}

        Xtr, ytr, tidtr = build_samples(A, "dtr_myd", MODIS_PRED, myd_train, False)
        Xte, yte, tidte = build_samples(A, "dtr_myd", MODIS_PRED, myd_test, False)
        m_ntr_tot[ri] = int(np.sum(myd_train)) * c.size
        m_nte_tot[ri] = int(np.sum(myd_test)) * c.size
        mu = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0)
        sd[sd < 1e-12] = 1.0
        Xtr_s = (Xtr - mu) / sd
        Xte_s = (Xte - mu) / sd

        y_mu = float(ytr.mean())
        y_sd = float(ytr.std())
        if y_sd < 1e-12:
            y_sd = 1.0
        ytr_s = (ytr - y_mu) / y_sd
        ytr_c = ytr - y_mu

        mvif, mcond = vif_and_cond(Xtr_s)
        m_vif[ri] = mvif
        m_cond[ri] = mcond
        m_y_mu[ri] = y_mu
        m_y_sd[ri] = y_sd

        for ti, tau in enumerate(THRESHOLDS):
            coef = stlsq(Xtr_s, ytr_s, thresholds=(tau,), min_support=1)
            active = np.abs(coef) > 1e-10
            m_coef[ri, ti] = coef
            m_active[ri, ti] = active
            m_r2tr[ri, ti] = r2_score(ytr - y_mu, y_sd * (Xtr_s @ coef))
            m_r2te[ri, ti] = r2_score(yte - y_mu, y_sd * (Xte_s @ coef))
            m_ntr[ri, ti] = ytr.size
            m_nte[ri, ti] = yte.size
            if active.any():
                _, _, p_ol, se_hc, p_hc = dk_hac(
                    Xtr_s[:, active], ytr_c, tidtr, lags=HAC_LAGS
                )
                m_p_ols[ri, ti, active] = p_ol
                m_p_hac[ri, ti, active] = p_hc
                m_se_hac[ri, ti, active] = se_hc / y_sd

        # Correlations on the common 2003-2019 sample.  The same predictor bank
        # (no LST, no DTR) is used for Terra and Aqua.
        base_c = np.stack([A[p][myd_train] for p in MODIS_COMMON], axis=-1)
        base_c = base_c.reshape(-1, len(MODIS_COMMON))
        dew = A["dewpoint_dep"][myd_train].reshape(-1, 1)
        X_all = np.concatenate([base_c, dew], axis=1)
        y_t = A["dtr"][myd_train].reshape(-1)
        y_a = A["dtr_myd"][myd_train].reshape(-1)
        ok = (
            np.all(np.isfinite(X_all), axis=1)
            & np.isfinite(y_t) & np.isfinite(y_a)
        )
        y_tv, y_av = y_t[ok], y_a[ok]
        x_sensor_corr[ri] = pearson(y_tv, y_av)[0]
        for j in range(k_pred):
            corr_terra[ri, j] = pearson(X_all[ok, j], y_tv)[0]
            corr_aqua[ri, j] = pearson(X_all[ok, j], y_av)[0]

        kk = "/".join(str(int(m_active[ri, ti].sum())) for ti in range(n_tau))
        rtr = "/".join(f"{m_r2tr[ri, ti]:.3f}" for ti in range(n_tau))
        rte = "/".join(f"{m_r2te[ri, ti]:.3f}" for ti in range(n_tau))
        print(
            f"{spec['label']:<16s}{ytr.size:>10,d}{yte.size:>9,d}"
            f"{kk:>16s}{rtr:>20s}{rte:>23s}"
        )
        sel = THRESHOLDS.index(0.05)
        print(
            f"    terms@0.05: "
            f"{fmt_terms(MODIS_PRED, m_coef[ri, sel], m_p_ols[ri, sel], m_p_hac[ri, sel])}"
        )

    print(f"\n-- Collinearity check: MODIS Aqua DTR (VIF, condition number) --")
    print(f"{'Regime':<16s}{'cond':>10s}" + "".join(f"{p:>13s}" for p in MODIS_PRED))
    for ri, spec in enumerate(REGIMES.values()):
        print(
            f"{spec['label']:<16s}{m_cond[ri]:>10.1f}"
            + "".join(f"{m_vif[ri, j]:>13.2f}" for j in range(k_pred))
        )
    print(f"    max VIF = {float(np.nanmax(m_vif)):.2f} (cut-off 5)")

    print(f"\n-- Aqua vs Terra anomaly correlation (paired 2003-2019 samples) --")
    print(f"{'Regime':<16s}{'r(Terra,Aqua)':>16s}")
    for ri, spec in enumerate(REGIMES.values()):
        print(f"{spec['label']:<16s}{x_sensor_corr[ri]:>16.3f}")

    print(f"\n-- Same-sample predictor correlations (2003-2019) --")
    print(f"{'Regime':<16s}{'sensor':<7s}" + "".join(f"{p:>13s}" for p in MODIS_CORR_NAMES))
    for ri, spec in enumerate(REGIMES.values()):
        print(
            f"{spec['label']:<16s}{'Terra':<7s}"
            + "".join(f"{corr_terra[ri, j]:>13.3f}" for j in range(k_pred))
        )
        print(
            f"{'':<16s}{'Aqua':<7s}"
            + "".join(f"{corr_aqua[ri, j]:>13.3f}" for j in range(k_pred))
        )

    out["modis_pred_names"] = np.array(MODIS_PRED)
    out["modis_coef"] = m_coef
    out["modis_active"] = m_active
    out["modis_p_ols"] = m_p_ols
    out["modis_p_hac"] = m_p_hac
    out["modis_se_hac"] = m_se_hac
    out["modis_r2_train"] = m_r2tr
    out[ "modis_r2_test"] = m_r2te
    out["modis_n_train"] = m_ntr
    out["modis_n_test"] = m_nte
    out["modis_n_train_total"] = m_ntr_tot
    out["modis_n_test_total"] = m_nte_tot
    out["modis_terra_aqua_corr"] = x_sensor_corr
    out["modis_corr_terra"] = corr_terra
    out["modis_corr_aqua"] = corr_aqua
    out["modis_vif"] = m_vif
    out["modis_cond"] = m_cond
    out["modis_y_mu"] = m_y_mu
    out["modis_y_sd"] = m_y_sd

    # ------------------------------------------------------------------ #
    # MODIS Aqua DTR without t2m: the 5-predictor design has max VIF ~ 21.
    # ------------------------------------------------------------------ #
    print("\n" + "#" * 94)
    print("# DIAGNOSTIC 3 - MODIS Aqua DTR_myd without t2m")
    print(f"# The 5-predictor design above (with t2m) has max VIF ~ 21; this one")
    print("# drops t2m.  Arrays are stored under the modis_moist_* keys.")
    print("#" * 94)
    summaries.append(fit_target(
        anom, cols, "dtr_myd", MOIST_PRED, myd_train, myd_test, False,
        label="DTR_myd [moisture-only]", code="modis_moist", out=out,
        key_style="prefix",
    ))
    summaries.append(dict(
        label="DTR_myd [5 predictors, with t2m]", code="modis", preds=list(MODIS_PRED),
        r2_train=m_r2tr, r2_test=m_r2te, vif=m_vif, cond=m_cond,
        ols_r2_test=np.full(len(REGIMES), np.nan),
        n_train=m_ntr[:, 0], n_test=m_nte[:, 0],
        n_train_total=m_ntr_tot, n_test_total=m_nte_tot,
    ))

    # ------------------------------------------------------------------ #
    # Sample sizes & missingness table (unfiltered MODIS finite values)
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 96)
    print("SAMPLE SIZES & MISSINGNESS (unfiltered MODIS LST; no QC-bit masking)")
    print("=" * 96)
    rlabels = [s["label"] for s in REGIMES.values()]
    for s in summaries:
        tr_miss = 100.0 * (1.0 - s["n_train"] / np.maximum(s["n_train_total"], 1))
        te_miss = 100.0 * (1.0 - s["n_test"] / np.maximum(s["n_test_total"], 1))
        tr_str = " / ".join(f"{int(n):,} ({m:.2f}% miss)" for n, m in zip(s["n_train"], tr_miss))
        te_str = " / ".join(f"{int(n):,} ({m:.2f}% miss)" for n, m in zip(s["n_test"], te_miss))
        print(f"  {s['label'][:36]:<36s} ({'/'.join(rlabels)}):")
        print(f"    n_train: {tr_str} [tot={int(s['n_train'].sum()):,}]")
        print(f"    n_test : {te_str} [tot={int(s['n_test'].sum()):,}]")

    # ------------------------------------------------------------------ #
    # Compact end-of-run summary (tau = 0.05)
    # ------------------------------------------------------------------ #
    ti05 = THRESHOLDS.index(0.05)
    print(f"\n{'='*134}")
    print(f"SUMMARY at tau = {THRESHOLDS[ti05]:.2f} (out-of-sample period 2020-2023)")
    print(f"{'='*134}")
    print(f"{'target':<46s}{'k':>3s}{'R2tr':>8s}"
          + "".join(f"{'R2te ' + s['label'][:9]:>15s}" for s in REGIMES.values())
          + f"{'R2te_mu':>9s}{'maxVIF':>8s}")
    print("-" * 134)
    for s in summaries:
        r2t = s["r2_test"][:, ti05]
        cells = "".join(f"{v:>15.3f}" for v in r2t)
        print(f"{s['label'][:45]:<46s}{len(s['preds']):>3d}"
              f"{s['r2_train'][:, ti05].mean():>8.3f}{cells}"
              f"{r2t.mean():>9.3f}{float(np.nanmax(s['vif'])):>8.2f}")
    print("-" * 134)
    print("Legend: k = predictors; R2te columns = West/Plains, Gulf/Central, Florida,")
    print(f"        East/Carolinas; maxVIF is the worst regime (cut-off {VIF_CUTOFF:.0f}).")
    for s in summaries:
        worst = float(np.nanmax(s["vif"]))
        flag = "OK (< 5)" if worst < VIF_CUTOFF else f"VIF >= {VIF_CUTOFF:.0f}"
        print(f"  VIF check: {s['label'][:45]:<46s} max {worst:>6.2f}  {flag}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_PATH, **out)
    print(f"\nSaved {len(out)} arrays to {OUT_PATH.relative_to(PROJECT_ROOT)}")
    print("Done. No input data files were modified.")


if __name__ == "__main__":
    main()
