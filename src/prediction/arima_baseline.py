"""
Forecast benchmark comparison on 0.25° block-averaged ERA5 across 36 test start
dates (January 2020 – December 2022, predicting 1–12 months ahead through 2023).

1. Pre-2020-only z-score normalization (months 0–239) to eliminate test-period leakage.
2. Seasonal differencing (D=1) in auto_arima with corrected lead-index alignment
   (fit-once fc[s - 240 + lead], rolling fit on [:s+1] -> fc_roll[lead - 1]).
3. One-sided boundary meridional differences to prevent odd-even 2Δy striping.
4. Autonomous coupled (T, q) RK4 rollout (evolving both T and q jointly without
   feeding observed future q), alongside unconstrained sin-only and forced sin+T_y PDE.
"""

import sys
import warnings
from pathlib import Path
import numpy as np
from pmdarima import auto_arima
from statsmodels.tsa.arima.model import ARIMA as sm_ARIMA

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common import (
    DATA_PATH,
    DX_NATIVE,
    PATCH_SIZE_025,
    REGIONS,
    deriv_y_2d,
    deriv_y_3d,
    extract_patch,
    load_coarsened_025,
    rk4_step_1d,
    rk4_step_coupled,
    stlsq,
)

N_TRAIN = 240  # 2000–2019 (indices 0..239)
N_STEPS = 12
LEADS_DISPLAY = [1, 3, 6, 12]


def compute_climatology(T_avg):
    month_of_year = np.arange(len(T_avg)) % 12
    return np.array([T_avg[month_of_year == m].mean() for m in range(12)])


def fit_models_pre2020(T, q):
    """Fit unconstrained sin-only, forced sin+T_y, and coupled (T, q) PDEs on months 1..239."""
    nt, ny, nx = T.shape
    t_arr = np.arange(nt, dtype=np.float64)
    sin_3d = np.sin(2.0 * np.pi * t_arr / 12.0)[:, None, None] * np.ones((1, ny, nx))
    cos_3d = np.cos(2.0 * np.pi * t_arr / 12.0)[:, None, None] * np.ones((1, ny, nx))
    Ty_3d = deriv_y_3d(T, dx=DX_NATIVE, boundary="onesided")

    dT = np.zeros_like(T)
    dq = np.zeros_like(q)
    dT[1:-1] = (T[2:] - T[:-2]) / 2.0
    dq[1:-1] = (q[2:] - q[:-2]) / 2.0

    v = np.zeros_like(T, dtype=bool)
    v[1 : N_TRAIN - 1, 1:-1, 1:-1] = True
    vi = v.ravel()

    # Unconstrained single-var (sin only under [0.2, 0.1, 0.05, 0.02])
    a_un = float(np.linalg.lstsq(sin_3d.ravel()[vi][:, None], dT.ravel()[vi], rcond=None)[0][0])

    # Forced sin + T_y
    X_st = np.column_stack([sin_3d.ravel()[vi], Ty_3d.ravel()[vi]])
    a_pde, b_pde = [float(x) for x in np.linalg.lstsq(X_st, dT.ravel()[vi], rcond=None)[0]]

    # Coupled (T, q) system: discover both dT/dt and dq/dt via STLSQ [0.1, 0.05, 0.02]
    names = ["sin", "cos", "T", "q", "T_y", "T*q"]
    Xm = np.column_stack([
        sin_3d.ravel(), cos_3d.ravel(), T.ravel(), q.ravel(), Ty_3d.ravel(), (T * q).ravel()
    ])[vi]
    cT = stlsq(Xm, dT.ravel()[vi], thresholds=(0.1, 0.05, 0.02), min_support=1)
    cq = stlsq(Xm, dq.ravel()[vi], thresholds=(0.1, 0.05, 0.02), min_support=1)

    dT_coeffs = {n: float(cT[i]) for i, n in enumerate(names) if abs(cT[i]) > 1e-10}
    dq_coeffs = {n: float(cq[i]) for i, n in enumerate(names) if abs(cq[i]) > 1e-10}
    return a_un, (a_pde, b_pde), dT_coeffs, dq_coeffs


def make_coupled_rhs(dT_coeffs, dq_coeffs):
    def rhs(Tf, qf, tv):
        sv = np.sin(2.0 * np.pi * tv / 12.0)
        cv = np.cos(2.0 * np.pi * tv / 12.0)
        Ty = deriv_y_2d(Tf, dx=DX_NATIVE, boundary="onesided")
        feats = {"sin": sv, "cos": cv, "T": Tf, "q": qf, "T_y": Ty, "T*q": Tf * qf}
        rT = sum(c * feats[k] for k, c in dT_coeffs.items())
        rq = sum(c * feats[k] for k, c in dq_coeffs.items()) if dq_coeffs else np.zeros_like(qf)
        return rT, rq
    return rhs


if __name__ == "__main__":
    print("=" * 80)
    print("Forecast Benchmark (0.25° ERA5, Pre-2020 Scaling, D=1 SARIMA, Autonomous MV)")
    print("=" * 80)

    ds = load_coarsened_025(DATA_PATH)
    for region in ["florida", "ga_al", "carolinas"]:
        rlabel = REGIONS[region]["label"]
        patch = extract_patch(ds, region, patch_size=PATCH_SIZE_025)
        T_raw = patch["t2m"].values.astype(np.float64)
        q_raw = patch["q"].values.astype(np.float64)

        # Strictly pre-2020 normalization (months 0..239)
        T_mu, T_sigma = float(T_raw[:N_TRAIN].mean()), float(T_raw[:N_TRAIN].std())
        q_mu, q_sigma = float(q_raw[:N_TRAIN].mean()), float(q_raw[:N_TRAIN].std())
        T = (T_raw - T_mu) / T_sigma
        q = (q_raw - q_mu) / q_sigma
        T_avg = T.mean(axis=(1, 2))
        nt = len(T_avg)

        # Seasonal ARIMA with D=1
        res = auto_arima(
            T_avg[:N_TRAIN], seasonal=True, m=12, D=1,
            start_p=0, max_p=3, start_q=0, max_q=3,
            start_P=0, max_P=2, start_Q=0, max_Q=2,
            trace=False, error_action="ignore", suppress_warnings=True, stepwise=True,
        )
        order, s_order = res.order, res.seasonal_order
        fit_1x = sm_ARIMA(T_avg[:N_TRAIN], order=order, seasonal_order=s_order).fit()
        fc_1x = np.asarray(fit_1x.forecast(steps=nt - N_TRAIN)).ravel()  # fc_1x[0] == month 240

        a_un, (a_pde, b_pde), dT_c, dq_c = fit_models_pre2020(T, q)
        rhs_un = lambda F, tv: a_un * np.sin(2.0 * np.pi * tv / 12.0)
        rhs_pde = lambda F, tv: a_pde * np.sin(2.0 * np.pi * tv / 12.0) + b_pde * deriv_y_2d(F, dx=DX_NATIVE, boundary="onesided")
        rhs_mv = make_coupled_rhs(dT_c, dq_c)

        print(f"\n--- {rlabel} ---")
        print(f"  SARIMA(D=1): {order} x {s_order}")
        print(f"  Unconstrained: ∂T/∂t = {a_un:.4f}·sin | Canonical PDE: {a_pde:.4f}·sin + {b_pde:.4f}·T_y")
        print(f"  Autonomous MV: ∂T/∂t={ {k: round(v,3) for k,v in dT_c.items()} }, ∂q/∂t={ {k: round(v,3) for k,v in dq_c.items()} }")

        starts = list(range(N_TRAIN, nt - N_STEPS))
        err2 = {m: {l: [] for l in LEADS_DISPLAY} for m in
                ["sin_only", "pde", "mv_auto", "sarima_1x", "sarima_roll", "persist", "clim_hist"]}

        n_sub = 10
        dt_sub = 1.0 / n_sub
        for s in starts:
            clim_hist = compute_climatology(T_avg[:s])
            m_roll = sm_ARIMA(T_avg[: s + 1], order=order, seasonal_order=s_order).fit()
            fc_roll = np.asarray(m_roll.forecast(steps=N_STEPS)).ravel()  # fc_roll[0] == month s+1

            T_s = T[s].copy()
            T_p = T[s].copy()
            T_m, q_m = T[s].copy(), q[s].copy()

            for step in range(1, N_STEPS + 1):
                tm = s + step - 1
                for sub in range(n_sub):
                    tv = tm + sub * dt_sub
                    T_s = rk4_step_1d(T_s, tv, dt_sub, rhs_un)
                    T_p = rk4_step_1d(T_p, tv, dt_sub, rhs_pde)
                    T_m, q_m = rk4_step_coupled(T_m, q_m, tv, dt_sub, rhs_mv)

                if step in LEADS_DISPLAY:
                    actual = T_avg[s + step]
                    err2["sin_only"][step].append((T_s.mean() - actual) ** 2)
                    err2["pde"][step].append((T_p.mean() - actual) ** 2)
                    err2["mv_auto"][step].append((T_m.mean() - actual) ** 2)
                    err2["sarima_1x"][step].append((fc_1x[s - N_TRAIN + step] - actual) ** 2)
                    err2["sarima_roll"][step].append((fc_roll[step - 1] - actual) ** 2)
                    err2["persist"][step].append((T_avg[s] - actual) ** 2)
                    err2["clim_hist"][step].append((clim_hist[(s + step) % 12] - actual) ** 2)

        print(f"  {'Lead':>4s} {'sin':>7s} {'sin+Ty':>7s} {'AutoMV':>7s} {'SARIMA1x':>9s} {'SARIMAroll':>10s} {'Persist':>8s} {'ClimHist':>9s}")
        for l in LEADS_DISPLAY:
            vals = {m: float(np.sqrt(np.mean(err2[m][l]))) for m in err2}
            print(f"  {l:>4d} {vals['sin_only']:>7.3f} {vals['pde']:>7.3f} {vals['mv_auto']:>7.3f} "
                  f"{vals['sarima_1x']:>9.3f} {vals['sarima_roll']:>10.3f} {vals['persist']:>8.3f} {vals['clim_hist']:>9.3f}")

    ds.close()
    print("\nDone!")
