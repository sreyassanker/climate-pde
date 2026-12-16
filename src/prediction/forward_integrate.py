"""
Multi-year forward integration numerical stability test on 0.25° block-averaged ERA5
across 22 annual January starts (2001–2022), evaluating:
1. Unconstrained single-variable ODE (sin only)
2. Canonical forced sin + T_y PDE
3. Autonomous coupled (T, q) PDE system (no observed future q leakage)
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
    deriv_y_2d,
    deriv_y_3d,
    extract_patch,
    load_coarsened_025,
    rk4_step_1d,
    rk4_step_coupled,
    stlsq,
)


def evaluate_forward(ds, region_key, n_steps=12, n_starts=22):
    patch = extract_patch(ds, region_key, patch_size=PATCH_SIZE_025)
    T_raw = patch["t2m"].values.astype(np.float64)
    q_raw = patch["q"].values.astype(np.float64)

    T = (T_raw - T_raw.mean()) / T_raw.std()
    q = (q_raw - q_raw.mean()) / q_raw.std()
    nt, ny, nx = T.shape
    T_avg = T.mean(axis=(1, 2))

    t_arr = np.arange(nt, dtype=np.float64)
    sin_3d = np.sin(2.0 * np.pi * t_arr / 12.0)[:, None, None] * np.ones((1, ny, nx))
    cos_3d = np.cos(2.0 * np.pi * t_arr / 12.0)[:, None, None] * np.ones((1, ny, nx))
    Ty_3d = deriv_y_3d(T, dx=DX_NATIVE, boundary="onesided")

    dT = np.zeros_like(T)
    dq = np.zeros_like(q)
    dT[1:-1] = (T[2:] - T[:-2]) / 2.0
    dq[1:-1] = (q[2:] - q[:-2]) / 2.0

    v = np.zeros_like(T, dtype=bool)
    v[1:-1, 1:-1, 1:-1] = True
    vi = v.ravel()

    a_un = float(np.linalg.lstsq(sin_3d.ravel()[vi][:, None], dT.ravel()[vi], rcond=None)[0][0])
    a_pde, b_pde = [
        float(x)
        for x in np.linalg.lstsq(
            np.column_stack([sin_3d.ravel()[vi], Ty_3d.ravel()[vi]]),
            dT.ravel()[vi],
            rcond=None,
        )[0]
    ]

    names = ["sin", "cos", "T", "q", "T_y", "T*q"]
    Xm = np.column_stack([
        sin_3d.ravel(), cos_3d.ravel(), T.ravel(), q.ravel(), Ty_3d.ravel(), (T * q).ravel()
    ])[vi]
    cT = stlsq(Xm, dT.ravel()[vi], thresholds=(0.1, 0.05, 0.02), min_support=1)
    cq = stlsq(Xm, dq.ravel()[vi], thresholds=(0.1, 0.05, 0.02), min_support=1)
    dT_c = {n: float(cT[i]) for i, n in enumerate(names) if abs(cT[i]) > 1e-10}
    dq_c = {n: float(cq[i]) for i, n in enumerate(names) if abs(cq[i]) > 1e-10}

    rhs_un = lambda F, tv: a_un * np.sin(2.0 * np.pi * tv / 12.0)
    rhs_pde = lambda F, tv: a_pde * np.sin(2.0 * np.pi * tv / 12.0) + b_pde * deriv_y_2d(F, dx=DX_NATIVE, boundary="onesided")

    def rhs_mv(Tf, qf, tv):
        sv = np.sin(2.0 * np.pi * tv / 12.0)
        cv = np.cos(2.0 * np.pi * tv / 12.0)
        Ty = deriv_y_2d(Tf, dx=DX_NATIVE, boundary="onesided")
        feats = {"sin": sv, "cos": cv, "T": Tf, "q": qf, "T_y": Ty, "T*q": Tf * qf}
        rT = sum(c * feats[k] for k, c in dT_c.items())
        rq = sum(c * feats[k] for k, c in dq_c.items()) if dq_c else np.zeros_like(qf)
        return rT, rq

    leads = [1, 3, 6, 12]
    err2 = {m: {l: [] for l in leads} for m in ["sin", "pde", "mv_auto", "persist", "clim_hist"]}
    # Actual annual January starts (2001 .. 2022).  The old code used
    # np.linspace(12, nt - n_steps - 12, 22), which is not January-aligned.
    start_indices = [12 * y for y in range(1, 23)]
    assert all(12 <= s <= nt - n_steps for s in start_indices), "start index out of range"

    n_sub = 10
    dt_sub = 1.0 / n_sub
    for s in start_indices:
        moy = np.arange(s) % 12
        clim_hist = np.array([T_avg[:s][moy == m].mean() for m in range(12)])
        Ts, Tp, Tm, qm = T[s].copy(), T[s].copy(), T[s].copy(), q[s].copy()
        for step in range(1, n_steps + 1):
            tm = s + step - 1
            for sub in range(n_sub):
                tv = tm + sub * dt_sub
                Ts = rk4_step_1d(Ts, tv, dt_sub, rhs_un)
                Tp = rk4_step_1d(Tp, tv, dt_sub, rhs_pde)
                Tm, qm = rk4_step_coupled(Tm, qm, tv, dt_sub, rhs_mv)
            if step in leads:
                actual = T_avg[s + step]
                err2["sin"][step].append((Ts.mean() - actual) ** 2)
                err2["pde"][step].append((Tp.mean() - actual) ** 2)
                err2["mv_auto"][step].append((Tm.mean() - actual) ** 2)
                err2["persist"][step].append((T_avg[s] - actual) ** 2)
                err2["clim_hist"][step].append((clim_hist[(s + step) % 12] - actual) ** 2)

    return a_un, (a_pde, b_pde), dT_c, dq_c, {
        m: {l: float(np.sqrt(np.mean(err2[m][l]))) for l in leads} for m in err2
    }


if __name__ == "__main__":
    print("=" * 72)
    print("Multi-Year Forward Stability (0.25°, 22 Annual January Starts, 2001–2022)")
    print("=" * 72)
    print("MODE: in-sample stability audit.  Standardization and every fitted")
    print("      coefficient use the full 2000-2023 record, so these RMSEs test")
    print("      numerical stability, not forecast skill.  For out-of-sample skill")
    print("      see src/prediction/full_domain_benchmark.py (train 2000-2019).")
    ds = load_coarsened_025(DATA_PATH)
    lead12 = {"sin": [], "pde": [], "mv_auto": [], "persist": [], "clim_hist": []}
    for reg in ["florida", "ga_al", "carolinas"]:
        a_un, (a_pde, b_pde), dT_c, dq_c, res = evaluate_forward(ds, reg)
        for m in lead12:
            lead12[m].append(res[m][12])
        print(f"\n--- {reg.upper()} ---")
        print(f"  sin-only={a_un:.4f} | sin+T_y=({a_pde:.4f}, {b_pde:.4f})")
        print(f"  Autonomous MV: dT={ {k: round(v,3) for k,v in dT_c.items()} }, dq={ {k: round(v,3) for k,v in dq_c.items()} }")
        print(f"  {'Lead':>4s} {'sin':>8s} {'sin+Ty':>8s} {'AutoMV':>8s} {'Persist':>8s} {'ClimHist':>9s}")
        for l in [1, 3, 6, 12]:
            print(f"  {l:>4d} {res['sin'][l]:>8.3f} {res['pde'][l]:>8.3f} {res['mv_auto'][l]:>8.3f} "
                  f"{res['persist'][l]:>8.3f} {res['clim_hist'][l]:>9.3f}")
    ds.close()
    print("\nLead-12 RMSE across the three regions (standardized units):")
    print(f"  {'model':<10s} {'min':>8s} {'max':>8s}")
    labels = {"sin": "sin", "pde": "sin+T_y", "mv_auto": "AutoMV",
              "persist": "Persist", "clim_hist": "ClimHist"}
    for m, v in lead12.items():
        print(f"  {labels[m]:<10s} {min(v):>8.3f} {max(v):>8.3f}")
    print("\nDone!")
