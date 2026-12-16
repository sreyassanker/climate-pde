# Climate-PDE: Evaluating sparse climate dynamics identification under seasonal dominance with geographic transfer and moisture coupling

[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![DOI: 10.5281/zenodo.25265887](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25265887-blue.svg)](https://doi.org/10.5281/zenodo.25265887)
[![Status: Diagnostic & Benchmark Framework](https://img.shields.io/badge/Status-Diagnostic%20%26%20Benchmark-blue.svg)](#overview)

---

### **Manuscript Reference**
> **Sreyas SS and Saied Pirasteh (2026).**  
> *Evaluating sparse climate dynamics identification under seasonal dominance with geographic transfer and moisture coupling.*  
> Manuscript (submitted).
>
> * **Framework Developer & Lead Author:** Sreyas SS (Institute of Artificial Intelligence, Shaoxing University / Amity Institute of Remote Sensing & Geoinformatics, Amity University, Noida, Uttar Pradesh 201313)  
> * **Research Supervisor & Corresponding Author:** Saied Pirasteh (Institute of Artificial Intelligence, Shaoxing University / Saveetha Institute; [`spirasteh71@gmail.com`](mailto:spirasteh71@gmail.com))

---

## Overview

**Climate-PDE** is an open-source computational framework for **empirical tendency equation discovery and spatial cross-validation** directly from multi-source gridded Earth observation and reanalysis data.

The framework discovers interpretable, parsimonious spatiotemporal empirical tendency equations (discrete spatial-difference ODEs on fixed finite-difference stencils) for regional atmospheric and surface thermal dynamics. It combines:
1. **Column-Normalized Strong-Form Sparse Regression (STLSQ):** Providing the computational tractability required to solve column-normalized sparse regression independently across all **1,456 terrestrial cells** of the 0.25° analysis grid (40 lat × 120 lon), with unnormalized raw-column STLSQ retained as a supplementary sensitivity comparison.
2. **Weak-Form Sparse Regression (WSINDy):** Projecting differential operators onto compact separable polynomial test functions to provide a complementary robustness test against observational derivative noise.
3. **Cross-Variable Thermodynamic Coupling:** Testing coupled temperature–moisture interactions (*T*\*·*q*\*, advective transport) beyond single-variable parameterizations.
4. **Spatial Block Cross-Validation:** Evaluating generalizability across **four non-overlapping regimes** (West/Plains, Gulf/Central, Florida, East/Carolinas) that partition every land cell, with leave-one-regime-out and pairwise folds in physical K/month units.
5. **Multi-Horizon Forward Numerical Forecasts:** Integrating discovered equations forward across 36 twelve-month forecast trajectories (2020–2022) evaluated at 1-, 3-, 6-, and 12-month leads at every land cell, benchmarking against **ODE2 + AR(1)**, **SARIMA(1,0,0)×(0,1,1)₁₂**, persistence, and a strictly causal walk-forward climatology.

---

## Discovered Empirical Tendency Equations

Applied to a 24-year (2000–2023, 288 monthly time steps) harmonized dataset at **0.25° block-averaged resolution** (40 × 120 grid, 1,456 land cells, four regimes) over the southeastern United States (25°N–35°N, 95°W–65°W), the framework finds:

### 1. Single-Variable Temperature Comparison
```math
\frac{\partial T^{\ast}}{\partial t} = a \sin\left(\frac{2\pi t}{12}\right) + b \frac{\partial T^{\ast}}{\partial y}
```
* **Fundamental Astronomical Insolation Harmonic:** Under unconstrained column-normalized STLSQ (*k* ≥ 1), sparse regression removes all spatial derivatives and recovers only sin(2π*t*/12) (*R*² = 0.747–0.893; >99.6% of the explained variance of the canonical two-term comparison), while forced *k* ≥ 2 over the 19-term library retains (*T*\*)² (*R*² = 0.749–0.895) rather than spatial gradients.
* **Canonical Two-Term Comparison:** Evaluating the two-term canonical `sin + ∂T*/∂y` form yields *b* = 0.061–0.081 across the three 6 × 6 diagnostic patches, acting as a statistical seasonal phase proxy (*r* = −0.970 with cos(2π*t*/12) in the 12-month climatological cycle) rather than physical advection.
* **Fit Quality:** Reported as out-of-sample skill, not a single pooled *R*². Leave-one-regime-out (test 2020–2023): RMSE = 1.09–1.98 K/month with the amplitude taken from the training regimes (*σ*_train). Reading the amplitude proxy from static geography instead (predicted `σ ∂T/∂t` from latitude, distance to coast, and 1° land fraction) lowers Florida LORO RMSE from 1.984 to 1.327 K/month and cuts the Florida amplitude bias from +79.8% to +39.5%. The geography regression has an in-sample *R*² of 0.923–0.954 on training cells; its out-of-fold *σ* prediction *R*² is 0.575–0.758 and is negative for Florida and East/Carolinas.

### 2. Multi-Variable Coupled Temperature–Moisture Dynamics
```math
\frac{\partial T^{\ast}}{\partial t} = a \sin\left(\frac{2\pi t}{12}\right) + b \frac{\partial T^{\ast}}{\partial y} + c \left(T^{\ast} \cdot q^{\ast}\right) + \dots
```
* Multi-variable discovery on standardized total fields under column-normalized STLSQ retains *T*\*·*q*\* across all three 6 × 6 patches (+0.136 to +0.554) with modest in-sample gains over single-variable discovery (per-pixel OLS Δ*R*² domain mean +0.0108, maximum +0.0328; patch *R*² = 0.788–0.900, trailing a purely temporal two-harmonic ODE at *R*² = 0.812–0.903), while PySINDy weak-form discovery on deseasonalized ERA5 anomalies removes all terms (*λ* ≥ 0.02). By contrast, an unfiltered native 0.05° MODIS–CHIRPS sensitivity analysis (finite LST values only; MODIS QC layers unavailable) yields nominal unadjusted post-selection Driscoll–Kraay moisture associations in Δ*T*_skin−air (*R*²_test = −0.016 to +0.064, max VIF = 1.12; predictors *q*, *P*, *P*_t−1 only, with dewpoint depression excluded because it contains *T*_2m), in the moisture-only ∂(LST′_day)/∂*t* model (*R*²_test = 0.020–0.051, max VIF = 2.67), and in MODIS Aqua DTR (*R*²_test = 0.176–0.342 with *T*_2m at max VIF = 20.87; 0.176–0.348 without it at max VIF = 2.99; Terra counterpart DTR_anom ranges from −0.056 to +0.119).

---

## Repository Structure

```
├── run_all.py                     # Master execution pipeline orchestrator
├── requirements.txt               # Pinned Python package dependencies (14 direct)
├── requirements-lock.txt          # Full transitive freeze of the tested venv
├── .env(example)                  # Template for NASA Earthdata credentials
├── LICENSE                        # MIT License
├── README.md                      # This comprehensive documentation guide
│
├── src/
│   ├── preprocessing/             # Multi-source data acquisition & harmonization
│   │   ├── download_era5.py       # Download monthly ERA5 reanalysis via Copernicus CDS API
│   │   ├── download_chirps.py     # Download CHIRPS v2.0 precipitation via Climate Hazards Center
│   │   ├── download_modis.py      # Download MODIS monthly LST (MOD11C3 & MYD11C3 v061)
│   │   └── merge_datasets.py      # Harmonize and merge into unified NetCDF (climate_multivariate.nc)
│   │
│   ├── discovery/                 # Sparse PDE discovery, sensitivity, and cross-validation
│   │   ├── pde_discovery.py       # PySINDy weak-form discovery & threshold sensitivity scans
│   │   ├── validate_pde.py        # Spatial block cross-validation across bioclimatic subregions
│   │   ├── pde_multivariate.py    # Coupled multivariate PDE discovery (temperature + moisture)
│   │   ├── robustness_checks.py   # WSINDy noise perturbation & integral projection validation
│   │   ├── bootstrap_ci.py        # Block bootstrap resampling (100 iterations, 12-month blocks)
│   │   ├── resolution_sensitivity.py # Spatial resolution sensitivity (0.05° native vs. 0.25° block-averaged)
│   │   ├── statistical_inference.py  # Driscoll-Kraay panel HAC standard errors & autocorrelation tests
│   │   ├── satellite_land_coupling.py # Satellite/land coupling diagnostics (skin-air diff, DTR, MODIS Aqua check)
│   │   ├── geographic_transfer.py    # Non-leaking geographic scaling of the thermal-inertia amplitude
│   │   └── tune_regularization.py # Sparsity threshold optimization for forward rollout stability
│   │
│   └── prediction/                # Forward integration & forecast benchmarking
│       ├── full_domain_benchmark.py # 12-month benchmark on all 1,456 cells, 4 regimes, 36 starts
│       ├── forward_integrate.py   # Legacy 3-patch forward integration vs. persistence and climatology
│       └── arima_baseline.py      # Legacy regional-mean SARIMA baseline comparison
│
├── figures/                       # Publication display items (Figures 1–8)
│   ├── scripts/                   # Individual figure generation scripts
│   │   ├── fig1_study_area.py     # Figure 1: Domain map, observations, and subregions
│   │   ├── fig2_methodology.drawio# Figure 2: Two observation tracks, discovery, validation
│   │   ├── fig3_pde_coefficient_maps.py # Figure 3: Domain-wide coefficient maps
│   │   ├── fig4_cross_validation.py     # Figure 4: Spatial cross-validation hexbin distributions
│   │   ├── fig5_multi_var_coupling.py   # Figure 5: Multi-variable coupling and T·q coefficient maps
│   │   ├── fig6_forward_skill.py        # Figure 6: Forward error trajectories & forecast skill
│   │   ├── fig7_new_diagnostics.py      # Figure 7: Satellite/land coupling diagnostics
│   │   └── fig8_geo_transfer_and_benchmark.py # Figure 8: Geographic transfer & full-domain skill
│   └── *.png/.pdf/.tiff           # Rendered publication figures (600 dpi, vector PDF, TIFF)
│
├── data/                          # Gridded NetCDF datasets (see Zenodo FAIR repository)
│   └── climate_multivariate.nc    # Unified harmonized dataset (296,347,410 bytes / 283 MiB, NetCDF4)
│
├── tests/
│   └── test_climate_pde.py        # 13 unittest checks (data, discovery, transfer, benchmark)
│
└── output/                        # Discovery outputs (.npz coefficient matrices & validation metrics)
```

---

## Quick Start & Installation

### 1. Clone & Set Up Virtual Environment

Climate-PDE requires Python $\ge 3.12$ (due to pinned `scipy==1.18.0`; `numpy`, `xarray`, `scikit-learn`, and `matplotlib` require $\ge 3.11$) and was last tested on Python 3.14.5 (macOS). `requirements.txt` pins the 14 direct dependencies to exact tested versions; `requirements-lock.txt` records the full transitive freeze. No `dask` is needed: the code never calls `xr.open_mfdataset`.

```bash
git clone https://github.com/sreyassanker/climate-pde.git
cd climate-pde

python3 -m venv venv
source venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

### 2. Download Harmonized Benchmark Data

The complete pre-processed and harmonized NetCDF dataset (`climate_multivariate.nc`, 296,347,410 bytes / 283 MiB, NetCDF4) is permanently archived on **Zenodo**:

* **DOI:** [10.5281/zenodo.25265887](https://doi.org/10.5281/zenodo.25265887) (Version v2; all-versions concept DOI: [10.5281/zenodo.20805498](https://doi.org/10.5281/zenodo.20805498))
* **Direct Record:** [https://zenodo.org/records/25265887](https://zenodo.org/records/25265887)

> **Note for `satellite_land_coupling.py`:** `data/climate_multivariate.nc` (from the Zenodo archive) is sufficient to run all analysis and figure scripts, including `src/discovery/satellite_land_coupling.py` (Figure 7). When the optional auxiliary file `data/era5/era5_monthly_2000-2023.nc` (`d2m`) is present, it is read directly; when absent, `satellite_land_coupling.py` analytically recovers `d2m` from `climate_multivariate.nc` specific humidity `q` via the exact inverse fixed-1013.25 hPa Magnus–Tetens equation (matching raw `d2m` within $< 10^{-6}\text{ K}$). Raw `d2m` can also be regenerated directly via `python3 src/preprocessing/download_era5.py` (Copernicus CDS API credentials required).

Download and place the file in the `data/` directory:

```bash
mkdir -p data
# Download via curl or browser:
curl -L -o data/climate_multivariate.nc "https://zenodo.org/records/25265887/files/climate_multivariate.nc?download=1"
```

To check the download, compare these file checksums:

| Hash | Value |
| :--- | :--- |
| MD5 | `7f79aa1e010164d312e344e01253fb26` |
| SHA-256 | `ebe23d90356fc264f71ac3aacbdc48b805f5fae7a5ead809198988bfe5779ccc` |
| Size | 296,347,410 bytes (283 MiB) |

---

## The Primary 0.25° Pipeline

Discovery, transfer testing and forecasting all run on the **0.25° block-averaged grid**, not on the 0.05° file directly. `common.load_coarsened_025()` averages each 5 × 5 block of the harmonized 0.05° fields, which gives:

| Quantity | Value |
| :--- | :--- |
| Analysis grid | 40 lat × 120 lon (25°N–35°N, 95°W–65°W) |
| Land cells (`land_mask == True`) | **1,456** |
| Regimes (disjoint, cover all cells) | West/Plains 446 · Gulf/Central 483 · Florida 179 · East/Carolinas 348 |
| Records | 288 months, 2000–2023 |
| Fit / test split | 2000–2019 (months 0–239) fit, 2020–2023 test |

The native 0.05° fields (288 × 200 × 600, 36,414 land pixels, unfiltered MODIS Terra/Aqua LST without QC bit-masking plus CHIRPS precipitation) are kept as a separate **satellite sensitivity track**; no coefficient in the primary reanalysis discovery pipeline is fitted on them.

### Scripts added for this pipeline

| Script | What it does | Output |
| :--- | :--- | :--- |
| `src/discovery/satellite_land_coupling.py` | Unfiltered 0.05° sensitivity analysis on deseasonalized anomalies: column-normalized STLSQ plus correlation, OLS, exported `se_hac`, and nominal post-selection Driscoll–Kraay panel HAC tests for `DTR_anom`, `d(DTR_anom)/dt`, `skin_air_diff_anom` and `d(lst_day_anom)/dt` in the four regimes, with MODIS Aqua DTR concordance and per-regime VIF / condition numbers | `output/satellite_land_coupling.npz` |
| `src/discovery/geographic_transfer.py` | Leave-one-regime-out and pairwise transfer of the seasonal-amplitude (apparent thermal-inertia) proxy in physical K/month. Method A uses `sigma_train`; Method B predicts `σ(∂T/∂t)` from static geography only (latitude, log(1 + distance to coast), ±0.5° land fraction); Method C uses the true held-out `sigma_test` as a leaky upper bound | `output/geographic_transfer.npz` |
| `src/prediction/full_domain_benchmark.py` | Benchmark on all 1,456 cells across 36 twelve-month forecast trajectories (Jan 2020 – Dec 2022 starts), evaluated at leads 1, 3, 6 and 12 in both standardised and kelvin units: sin ODE, sin + ∂T*/∂y, autonomous (T*, q*), ODE2 + AR(1), SARIMA(1,0,0)×(0,1,1)₁₂, persistence and causal climatology | `output/full_domain_benchmark.npz` |

Both discovery scripts and the benchmark write only to `output/`; the NetCDF input is opened read-only and never modified.

---

## Running the Pipeline

All scripts are executed from the **project root directory**:

### Fast Sanity Check (~30 seconds)
Runs single-variable discovery and cross-validation on 0.25° blocks:
```bash
python3 run_all.py --fast
```

### Full Reproduction Pipeline
Executes the complete pipeline: data checks, SINDy discovery across the 1,456 terrestrial cells of the 0.25° grid, block bootstrap resampling, resolution sensitivity, satellite/land coupling diagnostics, geographic transfer, the full-domain 12-month benchmark, and figure rendering:
```bash
python3 run_all.py
```

### Individual Execution Modules
Each validation item can be reproduced independently:

```bash
# Spatial cross-validation matrix (Table 2):
python3 src/discovery/validate_pde.py

# Statistical inference & Driscoll-Kraay panel HAC autocorrelation tests:
python3 src/discovery/statistical_inference.py

# Sparsity threshold sensitivity scan (Supplementary Table 2):
python3 src/discovery/pde_discovery.py --sensitivity

# Coupled multivariate equation discovery:
python3 src/discovery/pde_multivariate.py

# Resolution sensitivity (0.05° vs. 0.25°, Supplementary Table 1):
python3 src/discovery/resolution_sensitivity.py

# Block bootstrap confidence intervals (100 iterations, Supplementary Table 3):
python3 src/discovery/bootstrap_ci.py

# Satellite/land coupling diagnostics (Figure 7; uses d2m from auxiliary data/era5/era5_monthly_2000-2023.nc if present, else inverts q from climate_multivariate.nc):
python3 src/discovery/satellite_land_coupling.py

# Non-leaking geographic transfer of the thermal-inertia amplitude (Figure 8a):
python3 src/discovery/geographic_transfer.py

# Full-domain 12-month benchmark on all 1,456 cells (Figure 8b):
python3 src/prediction/full_domain_benchmark.py

# Publication figures 7 and 8:
python3 figures/scripts/fig7_new_diagnostics.py
python3 figures/scripts/fig8_geo_transfer_and_benchmark.py
```

### Running the Tests

The test suite uses only `unittest` and the pinned environment:

```bash
venv/bin/python -m unittest discover -s tests -v
```

It checks the harmonized NetCDF file, the 0.25° coarsening and land mask, column-normalized STLSQ scale invariance and single-variable discovery, geographic transfer, satellite `se_hac` outputs, and benchmark results. 13 tests run in about 11 s.

---

## Publication Figures

All publication figures match the display items in the submitted manuscript:

| Display Item | Description | Generation Script |
| :--- | :--- | :--- |
| **Figure 1** | Study domain, regional bioclimatic zones, and observation data sources | `python3 figures/scripts/fig1_study_area.py` |
| **Figure 2** | Conceptual architecture: both observation tracks (0.25° reanalysis, 0.05° satellite), sparse discovery, and validation including non-leaking geographic scaling and the ODE2 + AR(1) / SARIMA(1,0,0)×(0,1,1)₁₂ baselines | `figures/scripts/fig2_methodology.drawio` |
| **Figure 3** | Four-term exploratory diagnostic (`[sin, cos, T*, ∂T*/∂y]`, column-normalized STLSQ, `k ≥ 2`, flux-free stencil) coefficient and $R^2$ maps | `python3 figures/scripts/fig3_pde_coefficient_maps.py` |
| **Figure 4** | Spatial cross-validation hexbin density distributions across subregions | `python3 figures/scripts/fig4_cross_validation.py` |
| **Figure 5** | Multi-variable PDE discovery and dynamic temperature–moisture coupling ($T \cdot q$) | `python3 figures/scripts/fig5_multi_var_coupling.py` |
| **Figure 6** | Forward numerical integration error trajectories and forecasting benchmarks | `python3 figures/scripts/fig6_forward_skill.py` |
| **Figure 7** | Unfiltered 0.05° MODIS sensitivity analysis: skin-air difference and MODIS Aqua DTR skill, moisture coefficients with nominal post-selection HAC intervals, and Terra/Aqua agreement | `python3 figures/scripts/fig7_new_diagnostics.py` |
| **Figure 8** | Geographic transfer of the seasonal-amplitude (apparent thermal-inertia) proxy (A/B/C) and the full-domain 4-regime forecast benchmark | `python3 figures/scripts/fig8_geo_transfer_and_benchmark.py` |

---

## Data Sources & Provenance

| Observation Field | Variable | Source | Spatial Grid | Temporal Range | Official Data Portal |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **2m Temperature ($T$)** | Surface Air Temp | ERA5 Reanalysis | 0.25° CDS → 0.05° archive → 5×5 block-averaged 0.25° (primary) | 2000–2023 (Monthly) | [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/) |
| **Specific Humidity ($q$)** | Moisture Content | ERA5 (Derived) | 0.25° CDS → 0.05° archive → 5×5 block-averaged 0.25° (primary) | 2000–2023 (Monthly) | [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/) |
| **ERA5 total precipitation ($tp$)** | Archived only | ERA5 Reanalysis | 0.25° CDS → 0.05° archive | 2000–2023 (Monthly) | [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/) |
| **Precipitation ($P$)** | Satellite Rainfall | CHIRPS v2.0 | 0.05° Native | 2000–2023 (Monthly) | [Climate Hazards Center](https://data.chc.ucsb.edu/products/CHIRPS/v2.0/) |
| **Land Surface Temp ($LST$)** | Day/Night Thermal | MODIS Terra (MOD11C3) | 0.05° Native | 2000–2023 (Monthly) | [NASA Earthdata](https://search.earthdata.nasa.gov/) |
| **Land Surface Temp ($LST$)** | Day/Night Thermal | MODIS Aqua (MYD11C3) | 0.05° Native | 2002–2023 (Monthly) | [NASA Earthdata](https://search.earthdata.nasa.gov/) |

---

## Scope & Methodological Considerations

1. **Fundamental Astronomical Insolation Harmonic:** The sinusoidal driver sin(2π*t*/12) isolates the fundamental annual Fourier harmonic of solar insolation. Orbital eccentricity and declination geometry create higher harmonics, and net surface radiation is modulated by cloud albedo and moisture. The fundamental harmonic explains 74.7%–89.3% of the total tendency variance, which is more than 99.6% of the variance explained by the canonical model.
2. **Meridional Spatial Gradient Interpretation:** Canonical coefficients *b* = 0.18–0.24 across the four full-domain regimes and *b* = 0.061–0.081 across the three 6 × 6 diagnostic patches (standardised units per degree latitude) correspond to an implied transport speed of about 8 mm/s (22 km/month), roughly 125× slower than atmospheric winds (1–5 m/s). The term operates mathematically as an empirical spatial-phase adjustment capturing the seasonal latitudinal progression of regional warming and cooling rather than instantaneous fluid advection.
3. **Statistical Inference & Temporal Autocorrelation:** Due to spatial pseudoreplication across neighboring pixels, naive OLS underestimates parameter uncertainty by 3.9–4.3×. Time-clustered and Driscoll–Kraay panel HAC standard errors confirm that sin(2π*t*/12) is strongly supported (*P* < 10⁻¹⁶), whereas ∂*T*/∂*y* is statistically non-significant in continental regimes (Carolinas *P* = 0.100–0.360; GA/AL *P* = 0.076–0.346 across lag windows *L* ∈ {1, 2, 3, 6, 12}), reaching *P* = 0.014 only in Florida at *L* = 12 (*P* = 0.056–0.263 for *L* ≤ 6), which does not survive Bonferroni correction across 15 tests (*α* = 0.0033). Negative lag-2 autocorrelation (*r*₂ ≈ −0.47) is a known consequence of central finite differencing.
4. **Forecasting Benchmarking & Degrees of Freedom:** On all 1,456 land cells at leads 1, 3, 6, and 12 months (36 twelve-month forecast trajectories, 2020–2022 starts), the per-pixel RMSE of the sin and sin + ∂*T*\*/∂*y* forecasts is 1.98–2.24 K (and 2.21–2.41 K for Auto MV), while the strictly causal walk-forward climatology reaches 1.51–1.55 K, ODE2 + AR(1) 1.58–1.59 K, and SARIMA(1,0,0)×(0,1,1)₁₂ 1.49–1.71 K. Climatology has 12 free parameters per cell (17,472 across the domain) that memorize local geography, whereas the discovered models have 1–2 (sin and sin + ∂*T*\*/∂*y*) or a few (Auto MV) global parameters per regime, so the comparison trades skill for a transparent empirical tendency equation rather than a statistical lookup. Note that the sin-only forecast is identical to persistence at lead 12, because the annual harmonic integrates to zero over one year.
5. **Unfiltered Satellite Sensitivity (MODIS LST):** On deseasonalized 2020–2023 anomalies (finite LST values only; MODIS QC bit-masking layers unavailable in the harmonized archive), the skin-air difference model is well conditioned (max VIF 1.12) and reaches *R*² = −0.016 to +0.064 across the four regimes, with negative coefficients and nominal unadjusted post-selection Driscoll–Kraay HAC associations (*P* ≤ 1.8 × 10⁻³) on *q*, precipitation, and lagged precipitation (dewpoint depression is excluded because it contains *T*_2m). The unfiltered MODIS Aqua DTR cross-product sensitivity check is stronger (*R*² = 0.176–0.342 with *T*_2m in the candidate set, max VIF 20.87; 0.176–0.348 without *T*_2m, max VIF 2.99), and the Terra counterpart DTR_anom reaches *R*² = −0.056 to +0.119. Terra and Aqua agree only at *r* = 0.66–0.75, which sets the observational ceiling for any coupling diagnosed from a single sensor.
6. **Numerical Stability:** Forward Euler stepping is unconditionally unstable for central advection differences. Fourth-order Runge–Kutta (RK4) integration with 10 internal sub-steps per month (Δ*t* = 0.1 month) completely resolves stiffness and gives *O*(Δ*t*⁴) convergence with strict Courant–Friedrichs–Lewy stability (|*b* Δ*t* / Δ*y*| ≪ 2.828).

---

## Citation

If you find this computational framework or dataset useful in your research, please cite:

```bibtex
@dataset{sreyas2026climatedata,
  title={Climate-PDE harmonized dataset: 0.05 degree reanalysis and satellite fields for the southeastern United States, 2000-2023},
  author={SS, Sreyas and Pirasteh, Saied},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.25265887}
}

@software{sreyas2026climatepde,
  title={Climate-PDE: Evaluating sparse climate dynamics identification under seasonal dominance with geographic transfer and moisture coupling},
  author={SS, Sreyas and Pirasteh, Saied},
  year={2026},
  note={Manuscript submitted},
  doi={10.5281/zenodo.25265887}
}
```

---

## License

This software is released under the **MIT License**. See [`LICENSE`](LICENSE) for terms.
The harmonized dataset is distributed under the **Creative Commons Attribution 4.0 International (CC-BY 4.0)** license.
