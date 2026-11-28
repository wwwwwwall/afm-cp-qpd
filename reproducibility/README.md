# Reproducibility scripts (archival)

This folder holds the research scripts behind the numerical study in four
stages (CP ribbon prototype → clamped cantilever and fixed beam → transverse
refinement and finite-aperture QPD → compact calibration, confirmation set,
parameter-mismatch study, timings and synthetic wedge scans).

> **Status: archival, not runnable end-to-end from this repository.**
> The scripts were written for the original project tree. That tree also held
> about 11 MB of intermediate results (saved plate equilibria, truth/measurement
> ledgers, SHA256 manifests), the generated reports and the manuscript. The
> `verify_stage*.py` audits also check frozen SHA256 hashes of the original
> source files. These hashes no longer match, because the package was renamed
> from `src` to `cpqpd`.

## What is included

| Path | Content |
|---|---|
| `run_demo.py`, `stage2_demo.py` | Stage 1–2: CP ribbon, crosstalk scans, clamped cantilever, fixed-beam drift, 2D plate benchmark |
| `stage3_demo.py`, `stage3_report.py` | Stage 3: transverse refinement, root layer, finite-aperture detector, linear compliance calibration |
| `stage4_*.py`, `stage4_support.py` | Stage 4: compact (672-coefficient) calibration, confirmation set, boundary study, mismatch robustness, noise controls, timing, synthetic wedge scan, plots/report |
| `verify_stage{2,3,4}.py` | Independent re-computation audits used in the original tree |
| `results/stage3/linear_compliance_{standard,thin}.npz` | Zero-preload linear plate compliance grids (calibration sources) |
| `results/stage4/compact_{standard,thin}.json` | Compact analytic compliance calibrations (672 Chebyshev coefficients each) |
| `tests/` | Unit tests for helper functions inside the stage-4 scripts |

The two calibration families match the default `Geometry()` ("standard") and a
0.3 µm-thick variant ("thin"). Under the default `compliance_policy='strict'`,
`cpqpd` refuses to apply them to any other geometry or tip height.

## Using the calibrations from the library

```python
from cpqpd.cp_qpd import Geometry, Optics, force_forward
from cpqpd.refined import Refinement

state = force_forward(
    100e-9, 30e-9, g=Geometry(thickness=.3e-6), optics=Optics(),
    thermal_preload=100e-9,          # historical name: prescribed axial preload
    boundary_mode='cantilever_refined', ray_mode='space_fixed',
    refinement=Refinement(compliance='reproducibility/results/stage4/compact_thin.json'),
    sensitivity=True)
```

## Running the stage-4 scripts

Install the extra dependencies with `pip install -e '.[repro]'`, then run the
scripts from inside this folder (`cd reproducibility`). The light stage-4 entry
point and most modules regenerate their outputs under `reproducibility/results/`.
Those outputs are git-ignored. Some modules restore saved plate equilibria that
are not shipped here; they will stop with a missing-file error until you
regenerate them with the `--full` run.
