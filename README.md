# cpqpd: optical-lever force reconstruction for tilted AFM cantilevers

`cpqpd` is a pure NumPy/SciPy toolkit for modelling and inverting the
optical-lever signal of a tilted, clamped AFM cantilever loaded by normal and
lateral tip forces. It has three parts:

1. **Forward and inverse optical-lever model.** A curvature-potential (CP)
   centerline reduction with geometric transverse refinement, plus an optional
   linear compliance correction. A laser ray fixed in the laboratory frame is
   intersected with the deforming surface, and the reflected ray is detected by
   a Gaussian-spot quadrant photodiode (QPD) with finite aperture, dead gaps and
   roll. Every step has analytic total Jacobians. Constrained two-signal
   inversions (`known_fl`, `known_fn`, `wedge`) recover `FN`, `FT` and the
   friction coefficient `mu`.
2. **Independent nonlinear Föppl–von Kármán plate solver.** C1 Bogner–Fox–Schmit
   bending elements with Q2 membrane elements, clamped at the root, with Newton
   continuation. It does not call any CP code, so it serves as an independent
   2D benchmark for reduced cantilever models.
3. **Voltage-CSV reconstruction CLI** (`cpqpd-analyze`). The input is measured
   QPD voltages and an explicit instrument JSON (geometry, optics, 2×2 voltage
   map, local wedge angle). The output keeps every row and records rejection
   reasons, captured power and conditioning.

![Probe geometry and model reduction](docs/images/01_probe_and_reduction.png)

> [!IMPORTANT]
> All validation in this repository is **numerical (synthetic, quasi-static)**.
> The reduced model and the plate benchmark both use the isotropic FvK family.
> There is **no hardware validation** and no dynamic or real-time feedback
> validation. See [Scope and limitations](#scope-and-limitations).

## Installation

```bash
git clone https://github.com/wwwwwwall/afm-cp-qpd.git
cd afm-cp-qpd
python -m venv .venv && source .venv/bin/activate
pip install -e '.[test]'      # runtime deps: numpy, scipy
pytest -q
```

Tested with Python 3.12, NumPy 2.5 and SciPy 1.18.

## Quick start

```python
from cpqpd.cp_qpd import Geometry, Optics, force_forward
from cpqpd.cantilever import constrained_inverse

g  = Geometry()                     # 150×30×1 µm Si cantilever, 12° mount
op = Optics(waist=5e-4, aperture_half_width=1.5e-3, quadrant_gap=30e-6, roll_deg=3)

state = force_forward(80e-9, 20e-9, g=g, optics=op, x=.4, y=.04,
                      boundary_mode='cantilever_refined', ray_mode='space_fixed',
                      sensitivity=True)
fit = constrained_inverse(state['signal'], g, op, x=.4, y=.04,
                          constraint='known_fl', known=0., boundary_mode='cantilever_refined')
print(fit['fn'], fit['ft'])         # -> 8e-08, 2e-08
```

[`examples/quickstart.py`](examples/quickstart.py) also solves the same load on
the nonlinear plate benchmark (about 2 s on a laptop).

### Reconstructing measured wedge data

```bash
cpqpd-analyze --config instrument.json --input measured.csv --output reconstructed.csv
```

Templates are in [`examples/`](examples/): `instrument.schema-example.json`
contains illustrative values only, and `measured_wedge_header.csv` gives the
required columns `V_vert, V_lat, direction`. Optional columns are
`wedge_angle_deg, N_guess_N, mu_guess`. A normal-sensitivity calibration alone
does **not** determine the lateral gain; you must supply the full 2×2 voltage
map.

## Package layout

| Module | Content |
|---|---|
| `cpqpd.cp_qpd` | `Geometry`, `Optics`, CP ribbon forms, Weingarten reconstruction, QPD response, `force_forward`, tip-load mapping |
| `cpqpd.cantilever` | Clamped CP centerline, root torsion layer, space-fixed beam intersection, total Jacobians, `constrained_inverse`, `wedge_loads` |
| `cpqpd.refined` | Anticlastic and side-bending refinement, smooth root profile, linear compliance calibration (`Refinement`, `RefinedSurface`) |
| `cpqpd.compressed` | Compact analytic (Chebyshev) displacement-compliance calibration; online use reads only scalars |
| `cpqpd.plate_benchmark` | Independent nonlinear FvK plate (`PlateBenchmark`, `PlateSolution`) |
| `cpqpd.evaluation` | CSV helpers and failure-preserving error metrics |
| `cpqpd.cli` | `cpqpd-analyze` command |

[`reproducibility/`](reproducibility/) holds the archival research scripts and
the two shipped compliance calibrations. See its README for status.

## Summary of numerical results

These are from the synthetic study (details in `reproducibility/`):

- **Compact calibration.** 672 coefficients, chosen from zero-preload *linear*
  plate data before any nonlinear confirmation run. On 16 new nonlinear
  confirmation conditions with normalized white noise σ = 1e-5, the FN/FT RMSE
  is 0.218 / 0.316 nN. The paired bootstrap 95% CI for FT RMSE is
  [0.182, 0.427] nN. For comparison, the full-grid calibration gives
  0.302 nN FT RMSE.
- **Synthetic ±15° wedge round trip.** 42 actual nonlinear plate equilibria
  were computed with no interpolation, and 126 rows were reconstructed through
  the CSV interface. Compact-model FT RMSE is 0.138 nN; the interval
  [0.116, 0.159] nN covers technical noise only.
- **Negative result: fixed calibration under parameter mismatch.** Laser
  position, thickness, tip height and detector roll were perturbed jointly.
  FT RMSE rose to 13.2 nN, and only 6.25% of attempts met |Δμ| < 0.02.
  A calibration must match the deployed probe and optics.
- **Timing (Apple M5).** A compact static forward evaluation takes about 20 ms,
  against about 2.8 s for a plate forward solve. A constrained inverse takes
  0.4–0.8 s. This is not a hard-real-time claim.

![Compact calibration and confirmation](docs/images/03_compression_and_confirmation.png)

![Synthetic quasi-static wedge scan](docs/images/06_synthetic_quasistatic_scan.png)

## Scope and limitations

- Accuracy comes from a calibration-assisted hybrid model. It is **not** a
  parameter-free consequence of CP theory: a mixed-load analytical CP ribbon is
  not a clamped, free-ended cantilever solution.
- The empirical root layer does not prove full equilibrium. The FvK model is
  not an exact shell model for arbitrarily large rotations, and end-region
  transverse curvature remains mesh-sensitive.
- `thermal_preload` is a historical parameter name. It applies a **prescribed
  axial preload** only; no temperature field or thermal constraint is solved.
- Sign convention: right-handed, `f_beam = (-P, FT, -Q)`, `r_tip = (0, 0, -H)`,
  so the tip moment is `(H·FT, +H·P, 0)`.
- Still missing: real probe geometry and material data, independent lateral and
  electronic calibration, traceable wedge profiles with measured round-trip
  voltages, drift and sampling data, cross-probe repeats, and comparison with a
  3D or geometrically exact shell model.

## Theory reference

The CP formulation used here is from:

> Y. Cohen, A. Pandey, Y. Zhang, C. Maor and M. Moshe,
> "Curvature Potential Formulation for Thin Elastic Sheets",
> *Phys. Rev. Lett.* **137**, 188201 (2026). https://doi.org/10.1103/kmfj-zd9v

This repository does not redistribute the paper.

## License

MIT. See [LICENSE](LICENSE).
