"""
run_all.py — Climate-PDE Full Pipeline

Orchestrates the complete Climate-PDE workflow:
1. PDE discovery (PySINDy weak form) on anomaly data & threshold sensitivity
2. Robustness checks (noise sensitivity and WSINDy dominant term confirmation)
3. Single-variable PDE validation + spatial cross-validation (Table 2)
4. Multivariate PDE discovery for t2m and q (Section 3.2)
5. Forward integration and predictive skill assessment vs baselines (Section 3.3)
   - PDE numerical rollouts (forward_integrate.py)
   - Seasonal ARIMA benchmarks across 36 start dates (arima_baseline.py)
6. Resolution sensitivity analysis (0.05° vs 0.25°, Supplementary Table 1)
7. Block-bootstrap confidence intervals (100 replicates, Supplementary Table 3)
8. Satellite/land coupling, geographic transfer and full-domain benchmark
   (feeds Figure 7 and Figure 8 / Supplementary Table 4)
9. Generation of publication figures (fig1 and fig3–fig8; fig2 is a drawio schematic)

A full run takes about 6 minutes on the tested machine (macOS, venv Python 3.14.5).

Usage:
    python run_all.py              # Run full pipeline
    python run_all.py --fast       # Quick sanity check (discovery + validation + multivar)

Output:
    Discovery results saved under output/
    Figures saved under figures/
"""

import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SCRIPTS_DIR = Path(__file__).parent  # project root
DISCOVERY = SCRIPTS_DIR / "src" / "discovery"
PREDICTION = SCRIPTS_DIR / "src" / "prediction"
OUTPUT = SCRIPTS_DIR / "output"
OUTPUT.mkdir(exist_ok=True)
STAGES = []


def run(cmd, label, timeout=None):
    print(f"\n{'='*60}")
    print(f"[{label}]")
    print(f"{'='*60}")
    t0 = time.time()
    result = subprocess.run(cmd, cwd=SCRIPTS_DIR, capture_output=True, text=True, timeout=timeout)
    elapsed = time.time() - t0
    print(result.stdout[-2000:] if len(result.stdout) > 2000 else result.stdout)
    if result.stderr:
        print(f"STDERR: {result.stderr[-500:]}")
    print(f"  → Completed in {elapsed:.1f}s")
    STAGES.append({"label": label, "returncode": result.returncode, "elapsed_s": round(elapsed, 2)})
    if result.returncode != 0:
        raise RuntimeError(f"Stage '{label}' failed with exit code {result.returncode}")
    return result


def write_manifest():
    nc = SCRIPTS_DIR / "data" / "climate_multivariate.nc"
    h = hashlib.md5()
    if nc.exists():
        with open(nc, "rb") as f:
            for ch in iter(lambda: f.read(1024 * 1024), b""):
                h.update(ch)
    git_res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=SCRIPTS_DIR, capture_output=True, text=True)
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "git_commit": git_res.stdout.strip() if git_res.returncode == 0 else None,
        "dataset_path": str(nc.relative_to(SCRIPTS_DIR)),
        "dataset_bytes": nc.stat().st_size if nc.exists() else None,
        "dataset_md5": h.hexdigest() if nc.exists() else None,
        "stages": STAGES,
    }
    (OUTPUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    fast = "--fast" in sys.argv

    if fast:
        print("FAST MODE: running discovery + validation only")
        # Single-variable discovery (PySINDy weak form)
        run([sys.executable, str(DISCOVERY / "pde_discovery.py")], "Single-variable weak-form PDE discovery")

        # Single-variable validation + cross-validation
        run([sys.executable, str(DISCOVERY / "validate_pde.py")], "Single-variable validation + cross-validation")

        # Statistical inference & autocorrelation tests
        run([sys.executable, str(DISCOVERY / "statistical_inference.py")], "Statistical inference & panel autocorrelation")

        # Multivariate PDE discovery
        run([sys.executable, str(DISCOVERY / "pde_multivariate.py")], "Multivariate PDE discovery")

        print(f"\n{'='*60}")
        print(f"Quick check complete. Results in output/")
        print(f"To run the full pipeline (all stages and figures), use: python run_all.py")
        return

    print("CLIMATE-PDE: FULL PIPELINE")
    print("=" * 60)

    # 1. Single-variable PDE discovery (PySINDy weak form)
    run([sys.executable, str(DISCOVERY / "pde_discovery.py")], "Single-variable PDE discovery (weak form, PySINDy)", timeout=3600)
    # 1b. Sensitivity analysis (Supplementary Table 2)
    run([sys.executable, str(DISCOVERY / "pde_discovery.py"), "--sensitivity"], "Sensitivity analysis (Supplementary Table 2)", timeout=3600)

    # 1c. Robustness checks cited in Sections 2.2 / 3.1
    run([sys.executable, str(DISCOVERY / "robustness_checks.py")], "Weak-form confirmation + noise sensitivity", timeout=3600)

    # 2. Single-variable validation + cross-validation
    run([sys.executable, str(DISCOVERY / "validate_pde.py")], "Single-variable validation + cross-validation (Table 2)", timeout=3600)

    # 2b. Statistical inference & Driscoll-Kraay panel HAC autocorrelation tests
    run([sys.executable, str(DISCOVERY / "statistical_inference.py")], "Statistical inference & Driscoll-Kraay panel HAC (Section 2.1)", timeout=3600)

    # 3. Multivariate PDE discovery
    run([sys.executable, str(DISCOVERY / "pde_multivariate.py")], "Multivariate coupled PDE discovery", timeout=3600)

    # 4. Forward integration (22 annual January starts across 24-year record)
    run([sys.executable, str(PREDICTION / "forward_integrate.py")], "Forward integration multi-year stability (Section 3.3)", timeout=3600)

    # 4b. Seasonal ARIMA baseline comparison (36 start dates, Supplementary Table 4)
    run([sys.executable, str(PREDICTION / "arima_baseline.py")], "Seasonal ARIMA benchmark comparison across 36 start dates", timeout=1800)

    # 4c. Regularization threshold parameter scan for forward stability
    run([sys.executable, str(DISCOVERY / "tune_regularization.py")], "Regularization threshold parameter scan", timeout=1800)

    # 5. Resolution comparison
    run([sys.executable, str(DISCOVERY / "resolution_sensitivity.py")], "Resolution sensitivity analysis (Supplementary Table 1)", timeout=1800)

    # 6. Bootstrap confidence intervals (run inline if script exists)
    bootstrap_script = DISCOVERY / "bootstrap_ci.py"
    if bootstrap_script.exists():
        run([sys.executable, str(bootstrap_script)], "Bootstrap confidence intervals")

    # 6b. Satellite/land coupling diagnostics → output/satellite_land_coupling.npz (Figure 7)
    run([sys.executable, str(DISCOVERY / "satellite_land_coupling.py")], "Satellite/land coupling diagnostics (Supplementary Table 4, Figure 7)", timeout=3600)

    # 6c. Non-leaking geographic transfer → output/geographic_transfer.npz (Figure 8a–b)
    run([sys.executable, str(DISCOVERY / "geographic_transfer.py")], "Geographic transfer of thermal-inertia amplitude (Figure 8a–b)", timeout=3600)

    # 6d. Full-domain 12-month benchmark → output/full_domain_benchmark.npz (Figure 8c–f)
    run([sys.executable, str(PREDICTION / "full_domain_benchmark.py")], "Full-domain 12-month forecast benchmark (Figure 8c–f)", timeout=3600)

    # 7. Generate all figures (fig7/fig8 read the .npz files written just above)
    figs = sorted((SCRIPTS_DIR / "figures" / "scripts").glob("fig*.py"))
    for fg in figs:
        run([sys.executable, str(fg)], f"Figure: {fg.name}", timeout=3600)

    # 8. Manifest & Summary
    write_manifest()
    print(f"\n{'='*60}")
    print(f"PIPELINE COMPLETE")
    print(f"{'='*60}")
    print(f"  Results:  {OUTPUT}/")
    print(f"  Manifest: {OUTPUT / 'run_manifest.json'}")
    print(f"  Figures:  {SCRIPTS_DIR / 'figures'}/")


if __name__ == "__main__":
    main()
