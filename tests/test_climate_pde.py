"""Fast regression tests for the Climate-PDE analysis pipeline.

Run with either of these (no extra package needed):

    venv/bin/python -m unittest discover -s tests -v
    venv/bin/python -m pytest tests -q

Every check uses unittest assertions, so the suite also works under
``python -O`` (where bare ``assert`` statements are stripped).

Coverage
--------
1. Planted-coefficient recovery by ``common.stlsq`` (SINDy sanity check).
2. Ocean isolation: ``common.deriv_y_land`` never reads an ocean cell (I-01).
3. Land mask and ``extract_patch`` validation, including a ``-O`` subprocess
   run to prove the guard is not an ``assert`` (I-21).
4. Golden values from ``validate_pde._fit_patch`` and the saved ``.npz``
   outputs (benchmark metadata, satellite VIF, WSINDy empty active sets).
"""

import glob
import subprocess
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "discovery"))

import common  # noqa: E402
from common import (  # noqa: E402
    DATA_PATH,
    DX_NATIVE,
    deriv_y_land,
    extract_patch,
    load_coarsened_025,
    stlsq,
)

TERM_KEYS = [
    "sin", "cos", "T", "T^2", "T_x", "T_y", "T_xx", "T_yy", "T_xy",
    "T*T_x", "T*T_y", "T*T_xx", "T*T_yy", "T*T_xy",
    "T^2*T_x", "T^2*T_y", "T^2*T_xx", "T^2*T_yy", "T^2*T_xy",
]

N_LAND = 1456
GRID_SHAPE = (288, 40, 120)

_DS = None
_LOAD_WARNINGS = []


# A Cython wheel in this venv emits this once, on first import, with
# category RuntimeWarning.  It comes from the compiled extension, not from the
# project code (common.load_coarsened_025 alone raises nothing), so it is not
# counted as a pipeline warning.
_ABI_HINT = "binary incompatibility"


def setUpModule():
    """Load the 0.25° analysis grid once and record any RuntimeWarning."""
    global _DS, _LOAD_WARNINGS
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _DS = load_coarsened_025(DATA_PATH)
    _LOAD_WARNINGS = [
        w for w in rec
        if issubclass(w.category, RuntimeWarning) and _ABI_HINT not in str(w.message)
    ]


def tearDownModule():
    global _DS
    if _DS is not None:
        _DS.close()
        _DS = None


class PlantedCoefficientTest(unittest.TestCase):
    """stlsq must recover a known 2-term model and prune every other term."""

    @staticmethod
    def _design():
        nt, ny, nx = 288, 8, 8
        t = np.arange(nt)[:, None, None] * np.ones((1, ny, nx))
        y_idx = np.arange(ny)[None, :, None] * np.ones((nt, 1, nx))
        x_idx = np.arange(nx)[None, None, :] * np.ones((nt, ny, 1))
        # Smooth field: an annual harmonic modulated north-south, plus gentle
        # spatial structure.  The spatial terms must not be collinear, else the
        # exact two-term solution is not unique.
        T = (
            np.sin(2.0 * np.pi * t / 12.0) * (1.0 + 0.10 * y_idx)
            + 0.05 * np.cos(2.0 * np.pi * y_idx / ny)
            + 0.02 * np.sin(2.0 * np.pi * x_idx / nx)
        )
        terms = common.compute_singlevar_terms(T, dx=DX_NATIVE)
        valid = np.zeros_like(T, dtype=bool)
        valid[1:-1, 1:-1, 1:-1] = True
        vi = valid.ravel()
        X = np.column_stack([terms[k].ravel() for k in TERM_KEYS])[vi]
        y = (0.65 * terms["sin"] + 0.08 * terms["T_y"]).ravel()[vi]
        return X, y

    def test_recovers_planted_pair_with_paper_thresholds(self):
        X, y = self._design()
        coef = stlsq(X, y, thresholds=(0.2, 0.1, 0.05, 0.02), min_support=2)
        i_sin, i_ty = TERM_KEYS.index("sin"), TERM_KEYS.index("T_y")
        self.assertAlmostEqual(float(coef[i_sin]), 0.65, delta=1e-6)
        self.assertAlmostEqual(float(coef[i_ty]), 0.08, delta=1e-6)
        others = [k for j, k in enumerate(TERM_KEYS) if j not in (i_sin, i_ty)]
        for k in others:
            self.assertEqual(float(coef[TERM_KEYS.index(k)]), 0.0, msg=f"{k} not pruned")

    def test_recovers_planted_pair_without_min_support(self):
        X, y = self._design()
        coef = stlsq(X, y, thresholds=(0.01, 0.005), min_support=1)
        i_sin, i_ty = TERM_KEYS.index("sin"), TERM_KEYS.index("T_y")
        self.assertAlmostEqual(float(coef[i_sin]), 0.65, delta=1e-6)
        self.assertAlmostEqual(float(coef[i_ty]), 0.08, delta=1e-6)
        n_nonzero = int(np.sum(np.abs(coef) > 0.0))
        self.assertEqual(n_nonzero, 2)

    def test_exact_fit_residual_is_zero(self):
        X, y = self._design()
        coef = stlsq(X, y, thresholds=(0.2, 0.1, 0.05, 0.02), min_support=2)
        self.assertLess(float(np.max(np.abs(X @ coef - y))), 1e-9)

    def test_column_scale_invariance(self):
        """Column-normalized STLSQ must select identical support under column rescaling."""
        X, y = self._design()
        c_base = stlsq(X, y, thresholds=(0.2, 0.1, 0.05, 0.02), min_support=2, normalize=True)
        X_scaled = X.copy()
        i_ty = TERM_KEYS.index("T_y")
        X_scaled[:, i_ty] *= 100.0
        c_scaled = stlsq(X_scaled, y, thresholds=(0.2, 0.1, 0.05, 0.02), min_support=2, normalize=True)
        self.assertTrue(np.array_equal(np.abs(c_base) > 1e-10, np.abs(c_scaled) > 1e-10))
        self.assertAlmostEqual(float(c_scaled[i_ty] * 100.0), float(c_base[i_ty]), delta=1e-6)
        self.assertLess(float(np.max(np.abs(X_scaled @ c_scaled - X @ c_base))), 1e-9)


class OceanIsolationTest(unittest.TestCase):
    """No ocean cell may enter a meridional-derivative stencil (I-01)."""

    def setUp(self):
        self.land = np.asarray(_DS["land_mask"].values, dtype=bool)
        self.T = np.asarray(_DS["t2m"].values, dtype=np.float64)
        self.n_land = int(self.land.sum())

    def test_land_stencil_ignores_ocean_fill(self):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            base = deriv_y_land(self.T, self.land, dy=DX_NATIVE)
            big = self.T.copy()
            big[:, ~self.land] = 1e9
            fill_big = deriv_y_land(big, self.land, dy=DX_NATIVE)
            nan_fill = self.T.copy()
            nan_fill[:, ~self.land] = np.nan
            fill_nan = deriv_y_land(nan_fill, self.land, dy=DX_NATIVE)
        runtime = [w for w in rec if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(runtime, [], msg="deriv_y_land raised a RuntimeWarning")
        self.assertEqual(self.n_land, N_LAND)
        self.assertEqual(base[:, self.land].shape, (288, N_LAND))
        self.assertTrue(np.array_equal(base[:, self.land], fill_big[:, self.land]))
        self.assertTrue(np.array_equal(base[:, self.land], fill_nan[:, self.land]))
        self.assertTrue(np.all(np.isfinite(base[:, self.land])))

    def test_every_stencil_index_is_land(self):
        A, B, _ = common.land_derivative_stencil(self.land, dy=DX_NATIVE)
        flat = self.land.ravel()
        land_idx = np.flatnonzero(flat)
        self.assertTrue(bool(flat[A[land_idx]].all()))
        self.assertTrue(bool(flat[B[land_idx]].all()))


class LandMaskTest(unittest.TestCase):
    """Grid shape, land mask, data sanity, and the extract_patch guard (I-21)."""

    def test_grid_and_data_sanity(self):
        self.assertEqual(tuple(_DS["t2m"].shape), GRID_SHAPE)
        land = np.asarray(_DS["land_mask"].values, dtype=bool)
        self.assertEqual(int(land.sum()), N_LAND)
        self.assertEqual(_LOAD_WARNINGS, [], msg="load_coarsened_025 raised a RuntimeWarning")
        t2m = np.asarray(_DS["t2m"].values, dtype=np.float64)[:, land]
        precip = np.asarray(_DS["precip"].values, dtype=np.float64)[:, land]
        self.assertEqual(int(np.isnan(t2m).sum()), 0)
        self.assertTrue(bool(np.all(np.isfinite(precip))))
        self.assertTrue(bool(np.all(precip >= 0.0)))

    def test_extract_patch_raises_value_error_on_ocean(self):
        region = "_gulf_ocean_unit_test"
        common.REGIONS[region] = {
            "lat": (26.0, 28.0), "lon": (-88.0, -86.0), "label": "Gulf ocean test"
        }
        try:
            with self.assertRaises(ValueError):
                extract_patch(_DS, region)
        finally:
            common.REGIONS.pop(region, None)

    def test_guard_survives_python_optimization(self):
        """The land-mask check must not be an assert, so test it under -O."""
        code = (
            "import sys\n"
            f"sys.path.insert(0, {str(PROJECT_ROOT / 'src')!r})\n"
            "import common\n"
            "common.REGIONS['_gulf_ocean_unit_test'] = "
            "{'lat': (26.0, 28.0), 'lon': (-88.0, -86.0), 'label': 'gulf'}\n"
            "ds = common.load_coarsened_025(common.DATA_PATH)\n"
            "try:\n"
            "    common.extract_patch(ds, '_gulf_ocean_unit_test')\n"
            "    print('NO_ERROR')\n"
            "except ValueError:\n"
            "    print('VALUE_ERROR_OK')\n"
        )
        out = subprocess.run(
            [sys.executable, "-O", "-c", code],
            capture_output=True, text=True, timeout=600,
        )
        self.assertEqual(out.returncode, 0, msg=out.stderr[-2000:])
        self.assertIn("VALUE_ERROR_OK", out.stdout)


class GoldenValueTest(unittest.TestCase):
    """Lock the published numbers so a refactor cannot move them silently."""

    def test_florida_patch_fit(self):
        from discovery.validate_pde import _fit_patch

        patch = extract_patch(_DS, "florida")
        r1 = _fit_patch(patch, min_support=1)
        i_sin = r1["keys"].index("sin")
        self.assertAlmostEqual(float(r1["coef"][i_sin]), 0.648473, delta=1e-4)
        self.assertAlmostEqual(float(r1["r2"]), 0.746992, delta=1e-4)

        # Normalized primary k>=2 prunes T_y and retains only sin + T^2
        r2 = _fit_patch(patch, min_support=2)
        i_sin = r2["keys"].index("sin")
        i_t2 = r2["keys"].index("T^2")
        i_ty = r2["keys"].index("T_y")
        self.assertAlmostEqual(float(r2["coef"][i_sin]), 0.6499, delta=1e-3)
        self.assertAlmostEqual(float(r2["coef"][i_t2]), 0.0136, delta=1e-3)
        self.assertEqual(float(r2["coef"][i_ty]), 0.0)
        self.assertAlmostEqual(float(r2["r2"]), 0.7485, delta=1e-3)

        # Supplementary raw (unnormalized) sensitivity preserves legacy k>=2 fit
        r2_raw = _fit_patch(patch, min_support=2, normalize=False)
        self.assertAlmostEqual(float(r2_raw["coef"][i_sin]), 0.649689, delta=1e-4)
        self.assertAlmostEqual(float(r2_raw["coef"][i_ty]), 0.080922, delta=1e-4)
        self.assertAlmostEqual(float(r2_raw["r2"]), 0.748631, delta=1e-4)

    def test_full_domain_benchmark_npz(self):
        path = PROJECT_ROOT / "output/full_domain_benchmark.npz"
        if not path.exists():
            self.skipTest("output/full_domain_benchmark.npz is missing")
        d = np.load(path, allow_pickle=True)
        self.assertIn("(0,1,1)_12", str(d["sarima_spec"]))
        self.assertIn("field_mean_err_rms_k", d.files)
        self.assertNotIn("rmse_mean_k", d.files)
        names = [str(x) for x in d["model_names"]]
        leads = [int(x) for x in d["leads"]]
        rmse = np.asarray(d["rmse_k"], dtype=np.float64)
        i, j = names.index("ode2_ar1"), leads.index(12)
        self.assertEqual(rmse[:, i, j].size, 4)
        self.assertTrue(bool(np.all(rmse[:, i, j] >= 1.21)))
        self.assertTrue(bool(np.all(rmse[:, i, j] <= 1.90)))

    def test_satellite_coupling_npz(self):
        path = PROJECT_ROOT / "output/satellite_land_coupling.npz"
        if not path.exists():
            self.skipTest("output/satellite_land_coupling.npz is missing")
        d = np.load(path, allow_pickle=True)
        names = [str(x) for x in d["pred_names_dlst"]]
        self.assertEqual(names, ["q", "precip", "precip_lag", "dewpoint_dep"])
        self.assertLess(float(np.nanmax(d["vif_dlst"])), 5.0)
        self.assertLess(float(np.nanmax(d["vif_sad"])), 5.0)
        for req_key in ("se_hac_sad", "se_hac_dlst", "n_train_total_sad", "modis_se_hac", "modis_n_train_total"):
            self.assertIn(req_key, d.files)

    def test_wsindy_empty_active_sets(self):
        files = sorted(glob.glob(str(PROJECT_ROOT / "output/results_*_anomalies.npz")))
        if not files:
            self.skipTest("no output/results_*_anomalies.npz files")
        for f in files:
            d = np.load(f, allow_pickle=True)
            name = Path(f).name
            self.assertIn("status", d.files, msg=name)
            self.assertEqual(str(d["status"]), "empty_active_set", msg=name)
            self.assertEqual(float(np.max(np.abs(d["coefficients"]))), 0.0, msg=name)

    def test_magnus_d2m_inversion_roundtrip(self):
        from discovery import satellite_land_coupling as slc

        d2m_ref = np.array([260.0, 273.15, 290.5, 305.0], dtype=np.float32)
        t_c = d2m_ref.astype(np.float64) - 273.15
        es = 6.112 * np.exp((17.67 * t_c) / (t_c + 243.5))
        q = np.asarray((0.622 * es) / (1013.25 - 0.378 * es), dtype=np.float32)
        d2m_rec = slc.invert_magnus_d2m(q)
        self.assertTrue(np.allclose(d2m_rec, d2m_ref, atol=1e-4))
        self.assertTrue(np.isnan(slc.invert_magnus_d2m(np.array([np.nan], dtype=np.float32))[0]))

    def test_satellite_d2m_fallback_matches_raw(self):
        from discovery import satellite_land_coupling as slc
        import xarray as xr

        if not DATA_PATH.exists() or not slc.ERA5_PATH.exists():
            self.skipTest("climate_multivariate.nc or era5_monthly_2000-2023.nc is missing")
        with xr.open_dataset(DATA_PATH) as ds, xr.open_dataset(slc.ERA5_PATH) as e:
            q_sub = ds["q"][:24, :20, :20].values
            d2m_raw = e["d2m"][:24, :20, :20].values
        d2m_inv = slc.invert_magnus_d2m(q_sub)
        self.assertLess(float(np.nanmax(np.abs(d2m_inv - d2m_raw))), 1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
