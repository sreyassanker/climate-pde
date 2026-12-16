"""
Geographic transfer test: can a thermal-inertia amplitude be read from static
geography instead of from the held-out region's own temperature statistics?

Data
----
data/climate_multivariate.nc, coarsened to the 0.25° analysis grid with
common.load_coarsened_025(): 0.25° block-averaged ERA5 (5x5 block mean of the
0.05° harmonized archive, not native ERA5 0.25° values).  Only the 1,456 cells
with land_mask == True are used.  No data file is modified.

Static geography (never temperature or humidity)
------------------------------------------------
  lat             cell latitude (deg N)
  dist_coast_km   great-circle distance to the nearest ocean cell (~land_mask)
  land_frac_1deg  fraction of land cells inside the +-0.5 deg box (5x5 cells)

Target
------
  dTdt = central difference of t2m in K per month, arithmetic mean of t-1 and
  t+1 neighbours.  Split: train 2000-2019, test 2020-2023.

Regimes
-------
Same four rectangles as src/discovery/satellite_land_coupling.py.  Cells left
outside the literal rectangles are assigned to the nearest rectangle, so the
four regimes partition all 1,456 land cells without overlap.

Methods
-------
A  Baseline (current paper).  Normalized dT*/dt = a sin(2 pi t / 12) and
   a sin + b dT*/dy, fitted on the three training regimes with their training
   sigma (per-pixel std over 2000-2019), then rescaled by the scalar
   sigma_train (RMS of the training per-pixel amplitudes).
B  Non-leaking geographic scaling.  sigma_T of the training cells is regressed
   on (lat, log1p(dist_coast_km), land_frac_1deg) with OLS and with Ridge, and
   the held-out region is rescaled by the predicted sigma_hat.  The held-out
   temperature statistics are never used.
C  Leaky reference.  Same normalized model rescaled by the true held-out
   per-pixel sigma_test.  Upper bound, not a usable forecast.

Both a compact LORO table (leave-one-regime-out) and pairwise regime
cross-validation are printed, plus the fitted geography-to-sigma_T regressions.
The geography regression R2 (`geo_*_r2`) is an IN-SAMPLE fit on the training
cells.  Out-of-fold sigma prediction R2 (`geo_*_oof_r2_*`) compares the held-out
prediction with the held-out region's own sigma and is reported separately.
Outputs go to output/geographic_transfer.npz.

Run:
    python src/discovery/geographic_transfer.py
"""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common import DATA_PATH, deriv_y_land, load_coarsened_025  # noqa: E402

OUT_PATH = PROJECT_ROOT / "output/geographic_transfer.npz"

# lat bounds, lon bounds (lon negative = West).  Same four regimes as
# satellite_land_coupling.py.
REGIMES = {
    "west_plains":    dict(lat=(25.0, 35.0), lon=(-95.0, -90.0), label="West/Plains"),
    "gulf_central":   dict(lat=(25.0, 35.0), lon=(-90.0, -84.0), label="Gulf/Central"),
    "florida":        dict(lat=(25.0, 30.0), lon=(-83.0, -80.0), label="Florida"),
    "east_carolinas": dict(lat=(30.0, 35.0), lon=(-84.0, -75.0), label="East/Carolinas"),
}
REGIME_KEYS = list(REGIMES)

RIDGE_ALPHA = 1.0
AXIS_DEG = 0.25
R_EARTH_KM = 6371.0
GEO_NAMES = ["lat", "log1p(dist_coast_km)", "land_frac_1deg"]

METHODS = [
    "A_sin", "A_sinTy",
    "B_ols_sin", "B_ols_sinTy",
    "B_ridge_sin", "B_ridge_sinTy",
    "C_sin", "C_sinTy",
]
METHOD_NOTES = {
    "A_sin": "A  sigma_train, sin only",
    "A_sinTy": "A  sigma_train, sin+dT/dy",
    "B_ols_sin": "B  geo OLS, sin only",
    "B_ols_sinTy": "B  geo OLS, sin+dT/dy",
    "B_ridge_sin": "B  geo Ridge, sin only",
    "B_ridge_sinTy": "B  geo Ridge, sin+dT/dy",
    "C_sin": "C  sigma_test, sin (LEAKY)",
    "C_sinTy": "C  sigma_test, sin+dT/dy (LEAKY)",
}
LBL_W = 34


# --------------------------------------------------------------------------- #
# static geography
# --------------------------------------------------------------------------- #
def great_circle_km(lat1, lon1, lat2, lon2):
    """Haversine distance (km) between two broadcastable degree arrays."""
    p1 = np.deg2rad(lat1)
    p2 = np.deg2rad(lat2)
    dp = p2 - p1
    dl = np.deg2rad(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def dist_to_ocean_km(land_mask, lat, lon, chunk=512):
    """Great-circle distance from every land cell to the nearest ocean cell."""
    lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
    land_flat = land_mask.ravel()
    l_lat = lat2.ravel()[land_flat]
    l_lon = lon2.ravel()[land_flat]
    o_lat = lat2.ravel()[~land_flat]
    o_lon = lon2.ravel()[~land_flat]
    if o_lat.size == 0:
        return np.full(l_lat.size, np.nan)

    out = np.empty(l_lat.size)
    for i in range(0, l_lat.size, chunk):
        sl = slice(i, min(i + chunk, l_lat.size))
        d = great_circle_km(
            l_lat[sl, None], l_lon[sl, None], o_lat[None, :], o_lon[None, :]
        )
        out[sl] = d.min(axis=1)
    return out


def land_fraction_1deg(land_mask, radius=2):
    """Land fraction inside a (2r+1)^2 box, i.e. +-0.5 deg at 0.25 deg cells.

    The fraction is taken over in-domain neighbours only, i.e.
        uniform_filter(land) / uniform_filter(ones)
    with mode="constant", cval=0.  Cells of the box that fall outside the grid
    are dropped from both the numerator and the denominator, so inland borders
    of the domain (35 N, 95 W) are not mistaken for coastline.  Only real ocean
    cells inside the domain lower the value.
    """
    k = 2 * radius + 1
    ones = np.ones_like(land_mask, dtype=np.float64)
    num = uniform_filter(land_mask.astype(np.float64), size=k, mode="constant", cval=0.0)
    den = uniform_filter(ones, size=k, mode="constant", cval=0.0)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0.0)


def regime_columns(land_mask, lat, lon):
    """Column index (into the flat land vector) of each regime's cells."""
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
        dist = np.empty((len(REGIME_KEYS), n_reassigned))
        for i, key in enumerate(REGIME_KEYS):
            spec = REGIMES[key]
            dlat = np.maximum(
                0.0, np.maximum(spec["lat"][0] - p_lat, p_lat - spec["lat"][1])
            )
            dlon = np.maximum(
                0.0, np.maximum(spec["lon"][0] - p_lon, p_lon - spec["lon"][1])
            )
            dist[i] = np.hypot(dlat, dlon)
        nearest = dist.argmin(axis=0)
        for i, key in enumerate(REGIME_KEYS):
            sel = nearest == i
            if np.any(sel):
                cols[key] = np.concatenate([cols[key], land_pos[rem[sel]]])
    return cols, n_reassigned


# --------------------------------------------------------------------------- #
# statistics helpers
# --------------------------------------------------------------------------- #
def fit_geo_sigma(F, sigma, ridge=False, alpha=RIDGE_ALPHA):
    """OLS or Ridge fit of per-pixel sigma on static geography features.

    Features are standardized inside the training cells; the intercept is not
    penalized.  Returns (coef, r2) with coef = [intercept, slope...] on the
    standardized scale.
    """
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    X = np.column_stack([np.ones(len(Z)), Z])
    if ridge:
        pen = alpha * np.eye(X.shape[1])
        pen[0, 0] = 0.0
        coef = np.linalg.solve(X.T @ X + pen, X.T @ sigma)
    else:
        coef = np.linalg.lstsq(X, sigma, rcond=None)[0]
    yhat = X @ coef
    sst = float(np.sum((sigma - sigma.mean()) ** 2))
    r2 = 1.0 - float(np.sum((sigma - yhat) ** 2)) / sst if sst > 0 else 0.0
    return dict(coef=coef, mu=mu, sd=sd, r2=r2)


def predict_geo(fit, F):
    Z = (F - fit["mu"]) / fit["sd"]
    return np.column_stack([np.ones(len(Z)), Z]) @ fit["coef"]


def rmse_r2(y, yhat):
    y = y.ravel()
    yhat = yhat.ravel()
    rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum((y - yhat) ** 2)) / sst if sst > 0 else 0.0
    return rmse, r2


def amp_error_pct(y_true, y_pred):
    """Relative error of the mean per-pixel amplitude, in percent."""
    a_true = float(np.mean(y_true.std(axis=0)))
    a_pred = float(np.mean(y_pred.std(axis=0)))
    if a_true <= 1e-12:
        return 0.0
    return 100.0 * (a_pred - a_true) / a_true


# --------------------------------------------------------------------------- #
# one fold of the transfer test
# --------------------------------------------------------------------------- #
def evaluate_fold(data, geo_feats, train_cols, test_cols):
    """Fit on train_cols (2000-2019), score on test_cols (2020-2023)."""
    t_tr, t_te = data["train_months"], data["test_months"]
    sin_m = data["sin_month"]

    y_tr = data["dTdt"][np.ix_(t_tr, train_cols)]
    y_te = data["dTdt"][np.ix_(t_te, test_cols)]
    ty_tr = data["dTy"][np.ix_(t_tr, train_cols)]
    ty_te = data["dTy"][np.ix_(t_te, test_cols)]
    sin_tr = sin_m[t_tr][:, None]
    sin_te = sin_m[t_te][:, None]

    # per-pixel training amplitude (the only amplitude the model may learn)
    s_tr = y_tr.std(axis=0)
    s_tr = np.maximum(s_tr, 1e-8)
    s_tr_rms = float(np.sqrt(np.mean(s_tr ** 2)))
    s_te = y_te.std(axis=0)
    s_te_train = data["dTdt"][np.ix_(t_tr, test_cols)].std(axis=0)

    # geography -> sigma_T, fitted on training cells only
    F_tr = geo_feats[train_cols]
    F_te = geo_feats[test_cols]
    fit_ols = fit_geo_sigma(F_tr, s_tr, ridge=False)
    fit_rdg = fit_geo_sigma(F_tr, s_tr, ridge=True)
    s_hat_ols = np.maximum(predict_geo(fit_ols, F_te), 1e-8)
    s_hat_rdg = np.maximum(predict_geo(fit_rdg, F_te), 1e-8)

    # normalized designs (target and dT/dy divided by the same pixel amplitude)
    yn = y_tr / s_tr
    Xsin = np.tile(sin_tr, (1, y_tr.shape[1]))
    Xty = ty_tr / s_tr
    b_sin = np.linalg.lstsq(Xsin.ravel()[:, None], yn.ravel(), rcond=None)[0][0]
    b_both = np.linalg.lstsq(
        np.column_stack([Xsin.ravel(), Xty.ravel()]), yn.ravel(), rcond=None
    )[0]

    sigmas = {
        "A": np.full(y_te.shape[1], s_tr_rms),
        "B_ols": s_hat_ols,
        "B_ridge": s_hat_rdg,
        "C": s_te,
    }

    res = {}
    for tag, sig in sigmas.items():
        pred_sin = sig[None, :] * b_sin * sin_te
        pred_both = sig[None, :] * b_both[0] * sin_te + b_both[1] * ty_te
        for suffix, pred in (("sin", pred_sin), ("sinTy", pred_both)):
            name = f"{tag}_{suffix}"
            rmse, r2 = rmse_r2(y_te, pred)
            res[name] = dict(
                rmse=rmse, r2=r2, amp=amp_error_pct(y_te, pred), pred=pred
            )

    geo = {
        "ols": fit_ols,
        "ridge": fit_rdg,
        "sigma_train_mean": float(np.mean(s_tr)),
        "sigma_train_rms": s_tr_rms,
        "sigma_hat_ols_mean": float(np.mean(s_hat_ols)),
        "sigma_hat_ridge_mean": float(np.mean(s_hat_rdg)),
        "sigma_test_mean": float(np.mean(s_te)),
        # Out-of-fold sigma prediction: compare s_hat with the held-out cells'
        # own sigma (training period and test period, reported separately).
        "oof_r2_train_ols": rmse_r2(s_te_train, s_hat_ols)[1],
        "oof_r2_test_ols": rmse_r2(s_te, s_hat_ols)[1],
        "oof_r2_train_ridge": rmse_r2(s_te_train, s_hat_rdg)[1],
        "oof_r2_test_ridge": rmse_r2(s_te, s_hat_rdg)[1],
        "coef_sin": float(b_sin),
        "coef_both": b_both,
    }
    return res, geo, y_te


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    np.set_printoptions(suppress=True)

    ds = load_coarsened_025(DATA_PATH)
    lat = ds["lat"].values.astype(np.float64)
    lon = ds["lon"].values.astype(np.float64)
    land_mask = np.asarray(ds["land_mask"].values, dtype=bool)
    time = ds["time"].values
    yyyy = ds["time"].dt.year.values
    t2m = np.asarray(ds["t2m"].values, dtype=np.float64)
    ds.close()

    ny, nx = land_mask.shape
    n_land = int(land_mask.sum())
    print("=" * 92)
    print("GEOGRAPHIC TRANSFER TEST: STATIC-GEOGRAPHY THERMAL-INERTIA SCALING (0.25 deg)")
    print("=" * 92)
    print(f"0.25 deg grid: {ny} lat x {nx} lon | land cells (land_mask): {n_land:,}")
    if n_land != 1456:
        print(f"  NOTE: expected 1,456 land cells, found {n_land:,}")

    # ---- static geography (no temperature, no humidity) ----
    dist_coast = dist_to_ocean_km(land_mask, lat, lon)
    land_frac = land_fraction_1deg(land_mask)
    lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
    land_lat = lat2.ravel()[land_mask.ravel()]
    land_lon = lon2.ravel()[land_mask.ravel()]
    geo_feats = np.column_stack(
        [land_lat, np.log1p(dist_coast), land_frac.ravel()[land_mask.ravel()]]
    )
    print(
        f"Static geography: dist_coast_km {dist_coast.min():.0f}-{dist_coast.max():.0f} "
        f"(median {np.median(dist_coast):.0f}) | "
        f"land_frac_1deg {geo_feats[:, 2].min():.2f}-{geo_feats[:, 2].max():.2f}"
    )

    cols, n_reassigned = regime_columns(land_mask, lat, lon)
    print("\nRegime partition (disjoint, covers every land cell):")
    for key in REGIME_KEYS:
        print(f"  {REGIMES[key]['label']:<15s} {cols[key].size:>6,d} cells")
    print(
        f"  {n_reassigned:,d} cells outside the four literal rectangles assigned "
        "to the nearest regime"
    )

    # ---- target: dT/dt in K/month ----
    dTdt = np.full_like(t2m, np.nan)
    dTdt[1:-1] = (t2m[2:] - t2m[:-2]) / 2.0
    # dT/dy in K per degree latitude (flux-free land-only stencil; ocean cells never read)
    dTy = deriv_y_land(t2m, land_mask, dy=AXIS_DEG)

    data = dict(
        dTdt=dTdt[:, land_mask],
        dTy=dTy[:, land_mask],
        sin_month=np.sin(2.0 * np.pi * np.arange(t2m.shape[0]) / 12.0),
    )

    # split: a month enters a period only if its neighbours stay in that period
    def period_months(lo, hi):
        in_per = (yyyy >= lo) & (yyyy <= hi)
        ok = np.zeros_like(in_per)
        ok[1:-1] = in_per[1:-1] & in_per[:-2] & in_per[2:]
        return np.flatnonzero(ok)

    data["train_months"] = period_months(2000, 2019)
    data["test_months"] = period_months(2020, 2023)
    print(
        f"\nTarget dT/dt = central difference of t2m (K/month).  "
        f"Train 2000-2019: {data['train_months'].size} months | "
        f"Test 2020-2023: {data['test_months'].size} months"
    )

    # ---- leave-one-regime-out ----
    n_reg = len(REGIME_KEYS)
    n_meth = len(METHODS)
    loro = {m: dict(rmse=np.zeros(n_reg), r2=np.zeros(n_reg), amp=np.zeros(n_reg))
            for m in METHODS}
    geo_rows = []

    print(f"\n{'='*92}")
    print("LEAVE-ONE-REGIME-OUT (train 2000-2019 on 3 regimes, test 2020-2023)")
    print(f"{'='*92}")

    for ri, held in enumerate(REGIME_KEYS):
        tr_cols = np.concatenate([cols[k] for k in REGIME_KEYS if k != held])
        te_cols = cols[held]
        res, geo, y_te = evaluate_fold(data, geo_feats, tr_cols, te_cols)
        geo_rows.append((held, geo))

        print(
            f"\nHeld-out: {REGIMES[held]['label']}  "
            f"(train: {', '.join(REGIMES[k]['label'] for k in REGIME_KEYS if k != held)})"
        )
        print(
            f"  cells train {tr_cols.size:,d} | test {te_cols.size:,d} | "
            f"sigma_train (RMS) {geo['sigma_train_rms']:.4f} K/mo | "
            f"sigma_test (mean) {geo['sigma_test_mean']:.4f} K/mo | "
            f"sigma_hat OLS {geo['sigma_hat_ols_mean']:.4f} / "
            f"Ridge {geo['sigma_hat_ridge_mean']:.4f} K/mo"
        )
        print(
            f"  OOF sigma R2: vs held-out train-period sigma "
            f"OLS {geo['oof_r2_train_ols']:+.3f} / Ridge {geo['oof_r2_train_ridge']:+.3f}; "
            f"vs held-out test-period sigma "
            f"OLS {geo['oof_r2_test_ols']:+.3f} / Ridge {geo['oof_r2_test_ridge']:+.3f}"
        )
        print(f"  {'Method':<{LBL_W}s}{'RMSE[K/mo]':>12s}{'R2':>9s}{'amp err[%]':>12s}")
        print("  " + "-" * (LBL_W + 33))
        for m in METHODS:
            r = res[m]
            print(
                f"  {METHOD_NOTES[m]:<{LBL_W}s}{r['rmse']:>12.4f}"
                f"{r['r2']:>9.3f}{r['amp']:>+12.1f}"
            )
            loro[m]["rmse"][ri] = r["rmse"]
            loro[m]["r2"][ri] = r["r2"]
            loro[m]["amp"][ri] = r["amp"]

    # ---- pairwise regime cross-validation ----
    pairs = [
        (REGIME_KEYS[i], REGIME_KEYS[j])
        for i in range(n_reg) for j in range(i + 1, n_reg)
    ]
    pair = {m: dict(rmse=np.zeros(len(pairs)), r2=np.zeros(len(pairs)),
                    amp=np.zeros(len(pairs))) for m in METHODS}
    pair_labels = []

    print(f"\n{'='*92}")
    print("PAIRWISE REGIME CROSS-VALIDATION (train on 2 regimes, test on the other 2)")
    print(f"{'='*92}")
    print(
        f"{'train':<30s}{'test':<26s}{'A sin':>16s}{'B OLS sin':>16s}{'C sin':>16s}"
        "   (RMSE K/mo / R2)"
    )
    print("-" * 92)

    for pi, (a, b) in enumerate(pairs):
        held = [k for k in REGIME_KEYS if k not in (a, b)]
        tr_cols = np.concatenate([cols[a], cols[b]])
        te_cols = np.concatenate([cols[k] for k in held])
        res, _geo, _ = evaluate_fold(data, geo_feats, tr_cols, te_cols)
        pair_labels.append(f"{REGIMES[a]['label']}+{REGIMES[b]['label']}")
        for m in METHODS:
            pair[m]["rmse"][pi] = res[m]["rmse"]
            pair[m]["r2"][pi] = res[m]["r2"]
            pair[m]["amp"][pi] = res[m]["amp"]
        tr_lbl = f"{REGIMES[a]['label']}+{REGIMES[b]['label']}"
        te_lbl = "+".join(REGIMES[k]["label"] for k in held)
        cells = "".join(
            f"{res[m]['rmse']:>9.4f}/{res[m]['r2']:+.2f}"
            for m in ("A_sin", "B_ols_sin", "C_sin")
        )
        print(f"{tr_lbl:<30s}{te_lbl:<26s}{cells}")

    print("\nPairwise summary (mean over 6 folds):")
    print(f"  {'Method':<{LBL_W}s}{'RMSE[K/mo]':>12s}{'R2':>9s}{'amp err[%]':>12s}")
    print("  " + "-" * (LBL_W + 33))
    for m in METHODS:
        print(
            f"  {METHOD_NOTES[m]:<{LBL_W}s}{pair[m]['rmse'].mean():>12.4f}"
            f"{pair[m]['r2'].mean():>9.3f}{pair[m]['amp'].mean():>+12.1f}"
        )

    # ---- geography -> sigma_T regressions ----
    print(f"\n{'='*92}")
    print("FITTED GEOGRAPHY -> sigma_T(2000-2019) REGRESSIONS (training cells only)")    
    print("NOTE: R2 below is the IN-SAMPLE fit on training cells, not out-of-fold prediction.")
    print(f"Features: {', '.join(GEO_NAMES)}  (standardized; Ridge alpha = {RIDGE_ALPHA})")
    print(f"{'='*92}")
    print(f"{'Held-out':<16s}{'model':<8s}{'R2':>7s}{'intercept':>11s}"
          + "".join(f"{n[:12]:>14s}" for n in GEO_NAMES))
    for held, geo in geo_rows:
        for tag, fit in (("OLS", geo["ols"]), ("Ridge", geo["ridge"])):
            c = fit["coef"]
            print(
                f"{REGIMES[held]['label']:<16s}{tag:<8s}{fit['r2']:>7.3f}{c[0]:>11.4f}"
                + "".join(f"{v:>14.4f}" for v in c[1:])
            )
    print("  (sigma_T is the per-pixel std of dT/dt over 2000-2019, K/month)")

    # ---- save ----
    out = dict(
        method_names=np.array(METHODS),
        method_notes=np.array([METHOD_NOTES[m] for m in METHODS]),
        regime_keys=np.array(REGIME_KEYS),
        regime_names=np.array([REGIMES[k]["label"] for k in REGIME_KEYS]),
        regime_bounds=np.array(
            [list(REGIMES[k]["lat"]) + list(REGIMES[k]["lon"]) for k in REGIME_KEYS]
        ),
        geo_feature_names=np.array(GEO_NAMES),
        lat=lat, lon=lon, land_mask=land_mask, time=time,
        n_land=np.array(n_land),
        n_cells_per_regime=np.array([cols[k].size for k in REGIME_KEYS]),
        n_reassigned=np.array(n_reassigned),
        land_lat=land_lat, land_lon=land_lon,
        land_dist_coast_km=dist_coast,
        land_frac_1deg=geo_feats[:, 2],
        pair_labels=np.array(pair_labels),
        ridge_alpha=np.array(RIDGE_ALPHA),
        train_months=data["train_months"],
        test_months=data["test_months"],
    )
    # cell -> regime index (built directly, no Python set lookups)
    reg_of_cell = np.full(n_land, -1, dtype=np.int64)
    for i, k in enumerate(REGIME_KEYS):
        reg_of_cell[cols[k]] = i
    out["land_regime"] = reg_of_cell

    for m in METHODS:
        out[f"loro_rmse_{m}"] = loro[m]["rmse"]
        out[f"loro_r2_{m}"] = loro[m]["r2"]
        out[f"loro_amp_err_{m}"] = loro[m]["amp"]
        out[f"pair_rmse_{m}"] = pair[m]["rmse"]
        out[f"pair_r2_{m}"] = pair[m]["r2"]
        out[f"pair_amp_err_{m}"] = pair[m]["amp"]

    out["geo_ols_coef"] = np.array([g[1]["ols"]["coef"] for g in geo_rows])
    out["geo_ols_r2"] = np.array([g[1]["ols"]["r2"] for g in geo_rows])
    out["geo_ols_oof_r2_train_sigma"] = np.array([g[1]["oof_r2_train_ols"] for g in geo_rows])
    out["geo_ols_oof_r2_test_sigma"] = np.array([g[1]["oof_r2_test_ols"] for g in geo_rows])
    out["geo_ridge_coef"] = np.array([g[1]["ridge"]["coef"] for g in geo_rows])
    out["geo_ridge_r2"] = np.array([g[1]["ridge"]["r2"] for g in geo_rows])
    out["geo_ridge_oof_r2_train_sigma"] = np.array([g[1]["oof_r2_train_ridge"] for g in geo_rows])
    out["geo_ridge_oof_r2_test_sigma"] = np.array([g[1]["oof_r2_test_ridge"] for g in geo_rows])
    out["geo_feat_mu"] = np.array([g[1]["ols"]["mu"] for g in geo_rows])
    out["geo_feat_sd"] = np.array([g[1]["ols"]["sd"] for g in geo_rows])
    out["sigma_train_rms"] = np.array([g[1]["sigma_train_rms"] for g in geo_rows])
    out["sigma_train_mean"] = np.array([g[1]["sigma_train_mean"] for g in geo_rows])
    out["sigma_hat_ols_mean"] = np.array([g[1]["sigma_hat_ols_mean"] for g in geo_rows])
    out["sigma_hat_ridge_mean"] = np.array([g[1]["sigma_hat_ridge_mean"] for g in geo_rows])
    out["sigma_test_mean"] = np.array([g[1]["sigma_test_mean"] for g in geo_rows])
    out["coef_sin"] = np.array([g[1]["coef_sin"] for g in geo_rows])
    out["coef_sin_ty"] = np.array([g[1]["coef_both"] for g in geo_rows])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_PATH, **out)
    print(f"\nSaved {len(out)} arrays to {OUT_PATH.relative_to(PROJECT_ROOT)}")
    print("Done. No input data files were modified.")


if __name__ == "__main__":
    main()
