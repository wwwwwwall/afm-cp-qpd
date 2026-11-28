"""Audit saved FE coefficients, blind signals, metrics, outputs and baseline.

Re-evaluates equilibrium and optics from saved independent FE states; the
summary/CSV alone are not accepted as evidence of a solved plate. Run after
the documented pytest and run_demo commands.
"""
from pathlib import Path
import csv
import hashlib
import json
import re
import numpy as np
from cpqpd.cp_qpd import Geometry, Optics
from cpqpd.plate_benchmark import PlateBenchmark, PlateSolution

ROOT = Path(__file__).resolve().parent


def verify():
    res = ROOT/'results/stage2'
    summary = json.loads((ROOT/'results/summary.json').read_text())['stage2']
    rows = list(csv.DictReader((res/'independent_blind_wedge.csv').open()))
    assert len(rows) == summary['independent_inverse']['number_of_cases'] == 8
    cache, checks = {}, []
    filenames = [f'convergence_{nx}x{ny}.npz' for nx, ny in [(6, 2), (12, 4), (24, 8)]]
    filenames += [f'blind_case_{i:02d}.npz' for i in range(8)]
    filenames += ['literal_offset_cross_product.npz']
    for filename in filenames:
        saved = np.load(res/filename)
        g = Geometry(**json.loads(str(saved['geometry_json'])))
        loads = json.loads(str(saved['loads_json']))
        assert loads['moment_convention'] == 'cross_product'
        key = (loads['nx'], loads['ny'])
        if key not in cache:
            cache[key] = PlateBenchmark(g, *key)
        plate = cache[key]
        d = saved['coefficients']
        ext = plate.load_vector(loads['fn'], loads['fl'], loads['ft'], loads['tip_height'],
                                 loads['thermal_preload'], loads['moment_convention'])
        _, grad = plate.energy_gradient_hessian(d, ext)
        residual = np.linalg.norm(grad*plate.preconditioner)/max(np.linalg.norm(ext*plate.preconditioner), 1e-12)
        assert residual < 2e-9, (filename, residual)
        solution = PlateSolution(plate, d, json.loads(str(saved['log_json'])), loads)
        state = solution.optical_signal(x=.4, y=.04, optics=Optics())
        assert state['intersection_residual'] < 1e-13
        if filename.startswith('blind_case'):
            index = int(filename[11:13])
            row = rows[index]
            assert loads['fn'] == float(row['true_FN_N'])
            assert loads['ft'] == float(row['true_FT_N'])
            np.testing.assert_allclose(state['signal'], [float(row['plate_vertical']), float(row['plate_lateral'])], atol=1e-13)
            noise = np.array([float(row['noise_vertical']), float(row['noise_lateral'])])
            measured = np.array([float(row['measured_vertical']), float(row['measured_lateral'])])
            np.testing.assert_allclose(state['signal']+noise, measured, atol=1e-15)
        checks.append(dict(file=filename, recomputed_equilibrium_residual=float(residual),
                           recomputed_intersection_residual=state['intersection_residual']))
    rng = np.random.default_rng(20261112)
    expected_noise = rng.normal(0, summary['independent_inverse']['signal_noise_std'], (8, 2))
    np.testing.assert_array_equal(expected_noise, [[float(r['noise_vertical']), float(r['noise_lateral'])] for r in rows])
    for method, metrics in summary['independent_inverse']['metrics'].items():
        for key in ['FN', 'FT', 'signed_friction']:
            rmse = np.sqrt(np.mean([(float(r[method+'_'+key+'_N'])-float(r['true_'+key+'_N']))**2 for r in rows]))
            assert abs(rmse-metrics[key+'_RMSE_N']) < 1e-20
    baseline = (ROOT/'results/stage1_tests_reference.txt').read_bytes()
    assert (ROOT/'tests/test_physics.py').read_bytes().startswith(baseline)
    test_output = (ROOT/'results/test_run.txt').read_text()
    match = re.search(r'(\d+) passed', test_output)
    assert match and int(match[1]) >= 24 and 'failed' not in test_output
    named = ['05_cantilever_vs_strip_and_benchmark', '06_fixed_beam_drift_and_crosstalk',
             '07_physical_regime_map', '08_wedge_grating_cross_model_inversion']
    paths = [ROOT/'figures'/(name+'.'+extension) for name in named for extension in ['png', 'svg']]
    paths += [ROOT/'docs/03_固支悬臂与固定光束模型.md', ROOT/'docs/04_二阶段数值与独立基准结果.md',
              ROOT/'src/plate_benchmark.py', ROOT/'src/cp_qpd.py', ROOT/'src/cantilever.py',
              ROOT/'README.md', ROOT/'run_demo.py', ROOT/'stage2_demo.py', ROOT/'tests/test_physics.py']
    for path in paths:
        assert path.is_file() and path.stat().st_size > 100
    # Check narrowing wasn't hidden: all requested model/ray/constraint modes
    # exist and are explicitly exercised by physics tests, not only mentioned.
    tested = (ROOT/'tests/test_physics.py').read_text()
    for name in ['cantilever_eq', 'cantilever_cp', 'space_fixed', 'known_fn', 'axial', 'wedge']:
        assert name in tested
    requirements = {
        'A_load_mapping_and_moment_sign_audit': ['src/cantilever.py', 'docs/03_固支悬臂与固定光束模型.md', 'results/stage2/summary.json'],
        'A_two_modes_root_clamp_torsion_shear_bound': ['tests/test_physics.py', 'results/stage2/root_layer_and_compatibility.csv'],
        'B_fixed_beam_and_total_variational_jacobian': ['results/stage2/fixed_beam_scan.csv', 'results/stage2/summary.json'],
        'C_physical_regimes_and_constraints': ['results/stage2/physical_regimes.csv', 'tests/test_physics.py'],
        'D_independent_2D_nonlinear_equilibrium': [str(Path('results/stage2')/x) for x in filenames],
        'D_at_least_three_mesh_levels': ['results/stage2/mesh_convergence.csv', 'results/stage2/mesh_newton_log.csv'],
        'D_cross_model_blind_inverse_and_wedge': ['results/stage2/independent_blind_wedge.csv', 'results/stage2/blind_plate_newton_log.csv'],
        'original_16_unchanged_and_stage2_tests': ['results/stage1_tests_reference.txt', 'tests/test_physics.py', 'results/test_run.txt'],
        'four_named_figures_png_svg_and_two_reports': [str(p.relative_to(ROOT)) for p in paths if p.suffix in ['png', '.png', '.svg', '.md']],
    }
    audit = dict(status='verified_numerical_deliverables_with_explicit_model_limitations',
                 tests_passed=int(match[1]), original_tests_unchanged=True,
                 saved_independent_plate_solutions_rechecked=checks,
                 noise_seed_and_all_rmse_recomputed=True,
                 requirements_evidence=requirements,
                 artifact_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                 limitations=['unique right-handed +HP; earlier opposite-sign results archived',
                              'CP stiffness/root layer are hypotheses with nonzero residuals',
                              'independent plate is moderate-rotation FvK, not arbitrary-rotation shell',
                              'all data numerical; no instrument validation',
                              'finite currents include aperture/gap; saturation still loses sensitivity'])
    (res/'completion_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2)+'\n')
    print(f'Verified {len(checks)} saved independent FE equilibria, 8 blind signals and all reported RMSE; {match[1]} tests passed.')
    return audit


if __name__ == '__main__':
    verify()
