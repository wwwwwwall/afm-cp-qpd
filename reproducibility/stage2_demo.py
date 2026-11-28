"""All stage-two benchmarks are independently solved numerical experiments.

Called by run_demo.py; never substitutes CP-generated signals for the blind
plate data. All meshes, Newton logs, optical outputs and noise are saved.
"""
from pathlib import Path
from dataclasses import replace
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from cpqpd.cp_qpd import (Geometry, Optics, forward, force_forward, cantilever_loads,
                        optical_readout, compatibility)
from cpqpd.cantilever import (CPTransport, gamma_b, cantilever_curvature,
                            constrained_inverse, wedge_loads, root_layer_balance_residual)
from cpqpd.plate_benchmark import PlateBenchmark

ROOT = Path(__file__).resolve().parent
RES, FIG = ROOT/'results/stage2', ROOT/'figures'
G = replace(Geometry(), thickness=.3e-6)
O = Optics()
X, Y, HEIGHT, PRELOAD = .4, .04, 10e-6, .1e-6
COLORS = ['#2463A5', '#1C987C', '#D47726', '#7957A3']


def clean(v):
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, np.generic):
        return clean(v.item())
    if isinstance(v, float) and not np.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    return v


def table(name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (RES/name).open('w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)


def save(fig, name):
    for extension in ['png', 'svg']:
        fig.savefig(FIG/(name+'.'+extension), dpi=190)
    plt.close(fig)


def angle(a, b):
    return float(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b)))


def save_solution(name, sol):
    np.savez_compressed(RES/(name+'.npz'), coefficients=sol.coefficients,
                        geometry_json=json.dumps(sol.plate.g.__dict__),
                        loads_json=json.dumps(sol.loads), log_json=json.dumps(sol.log),
                        element='BFS_C1_bicubic_plus_Q2_membrane', quadrature=5)


def benchmark_comparison():
    print('Stage 2: independent nonlinear plate, 6x2 / 12x4 / 24x8 meshes...', flush=True)
    solutions, rows, newton_rows = [], [], []
    for nx, ny in [(6, 2), (12, 4), (24, 8)]:
        start = time.perf_counter()
        plate = PlateBenchmark(G, nx, ny)
        sol = plate.solve(1e-7, ft=3e-8, thermal_preload=PRELOAD)
        solutions.append(sol)
        state = sol.optical_signal(x=X, y=Y, optics=O)
        row = dict(nx=nx, ny=ny, ndof=plate.ndof,
                   vertical=state['signal'][0], lateral=state['signal'][1],
                   normal_x=state['normal'][0], normal_y=state['normal'][1], normal_z=state['normal'][2],
                   w_laser_m=state['position'][2], drift_x=state['spot_drift'][0], drift_y=state['spot_drift'][1],
                   intersection_residual=state['intersection_residual'],
                   final_relative_equilibrium_residual=sol.log[-1]['relative_residual'],
                   elapsed_seconds=time.perf_counter()-start)
        rows.append(row)
        for record in sol.log:
            newton_rows.append(dict(nx=nx, ny=ny, **record))
        save_solution(f'convergence_{nx}x{ny}', sol)
        print(f'  mesh {nx}x{ny}: {plate.ndof} DOF, residual {row["final_relative_equilibrium_residual"]:.3e}', flush=True)
    table('mesh_convergence.csv', rows); table('mesh_newton_log.csv', newton_rows)
    fine = solutions[-1]
    ref = fine.optical_signal(x=X, y=Y, optics=O)
    for row in rows:
        nn = np.array([row[k] for k in ['normal_x', 'normal_y', 'normal_z']])
        row['normal_angle_to_finest_rad'] = angle(nn, ref['normal'])
        row['signal_norm_to_finest'] = np.linalg.norm(np.array([row['vertical'], row['lateral']])-ref['signal'])
    table('mesh_convergence.csv', rows)
    mapped = cantilever_loads(1e-7, 0., 3e-8, HEIGHT, G, PRELOAD)
    z = mapped['z']
    qeq = (3-2*X)*z[1]/4+z[2]
    strip_z = [gamma_b(G)*z[0], gamma_b(G)*qeq, z[3]]
    models = [('strip_a3', strip_z), ('cantilever_eq', z), ('cantilever_cp', z)]
    comparison = []
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    xs = np.linspace(-.5, .5, 85)
    truth = [fine.evaluate(x, 0) for x in xs]
    ax[0, 0].plot(xs+.5, [s['position'][2]*1e6 for s in truth], 'k-', lw=2, label='Independent 2D plate')
    ax[0, 1].plot(xs+.5, [s['normal'][0] for s in truth], 'k-', lw=2, label='Independent 2D plate')
    for color, (mode, zz) in zip(COLORS, models):
        surface = CPTransport(zz, G, mode, eq_x=X)
        states = [surface.evaluate(x, 0) for x in xs]
        ax[0, 0].plot(xs+.5, [s['position'][2]*1e6 for s in states], color=color, label=mode)
        ax[0, 1].plot(xs+.5, [s['normal'][0] for s in states], color=color, label=mode)
        predicted = forward(zz, x=X, y=Y, g=G, optics=O, boundary_mode=mode, ray_mode='space_fixed')
        comparison.append(dict(model=mode, normal_angle_error_rad=angle(predicted['normal'], ref['normal']),
                               vertical_error=predicted['signal'][0]-ref['signal'][0],
                               lateral_error=predicted['signal'][1]-ref['signal'][1],
                               drift_x_error=predicted['spot_drift'][0]-ref['spot_drift'][0],
                               drift_y_error=predicted['spot_drift'][1]-ref['spot_drift'][1],
                               displacement_error_m=predicted['position'][2]-ref['position'][2]))
    table('cross_model_discrepancy.csv', comparison)
    ax[0, 0].set(xlabel='Position s/L', ylabel='Centerline w (um)', title='(a) Same forces, different boundary models')
    ax[0, 1].set(xlabel='Position s/L', ylabel='Centerline normal component nX', title='(b) Clamp versus strip curvature')
    for aa in ax[0]:
        aa.legend(frameon=False, fontsize=8)
    ds = [r['ndof'] for r in rows]
    ax[1, 0].plot(ds, [r['w_laser_m']*1e6 for r in rows], 'o-', color=COLORS[0])
    ax[1, 0].set(xlabel='Independent plate DOF', ylabel='Fixed-beam height (um)', title='(c) Three-level mesh refinement')
    ax[1, 1].loglog(ds[:-1], [r['normal_angle_to_finest_rad'] for r in rows[:-1]], 'o-', color=COLORS[1])
    ax[1, 1].set(xlabel='Independent plate DOF', ylabel='Normal error to finest mesh (rad)', title='(d) Discretization error, not CP error')
    save(fig, '05_cantilever_vs_strip_and_benchmark')
    # Repeat the unique physical load as an equilibrium reproducibility audit.
    literal = fine.plate.solve(1e-7, ft=3e-8, thermal_preload=PRELOAD, moment_convention='cross_product')
    save_solution('literal_offset_cross_product', literal)
    literal_state = literal.optical_signal(x=X, y=Y, optics=O)
    return fine.plate, dict(mesh_convergence=rows, model_discrepancy=comparison,
                            reference_plate_signal=ref['signal'], reference_plate_normal=ref['normal'],
                            moment_sign_audit=dict(convention='cross_product',M_v=mapped['M_tip_v'],
                                                   recomputed_cross_product_M_v=mapped['M_tip_v'],
                                                   reference_signal=ref['signal'], repeat_signal=literal_state['signal']))


def fixed_beam_scan():
    print('Stage 2: fixed-beam drift, total Jacobian and root residual scan...', flush=True)
    rows = []
    for fn in np.linspace(0, 1.2e-7, 25):
        kw = dict(fn=fn, ft=.3*fn, thermal_preload=PRELOAD, g=G, x=X, y=Y)
        fixed = force_forward(**kw)
        material = force_forward(**kw, ray_mode='material_tracking')
        pos = material['position']/G.length
        u = pos[0]-(X+.5)
        asymptote = pos[2]*np.tan(np.deg2rad(G.mount_deg))-u
        rows.append(dict(fn_N=fn, drift_x=fixed['spot_drift'][0], drift_y=fixed['spot_drift'][1],
                         asymptotic_drift_x=asymptote, intersection_residual=fixed['intersection_residual'],
                         fixed_vertical=fixed['signal'][0], material_vertical=material['signal'][0],
                         fixed_lateral=fixed['signal'][1], material_lateral=material['signal'][1],
                         vertical_drift_increment=fixed['signal'][0]-material['signal'][0],
                         lateral_drift_increment=fixed['signal'][1]-material['signal'][1]))
    table('fixed_beam_scan.csv', rows)
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.7))
    fns = np.array([r['fn_N'] for r in rows])*1e9
    ax[0, 0].plot(fns, [r['drift_x']*G.length*1e6 for r in rows], color=COLORS[0], label='Newton intersection')
    ax[0, 0].plot(fns, [r['asymptotic_drift_x']*G.length*1e6 for r in rows], '--', color=COLORS[2], label='First displacement expansion')
    ax[0, 0].set(xlabel='FN (nN)', ylabel='Longitudinal drift (um)', title='(a) A fixed beam changes material coordinates')
    ax[0, 0].legend(frameon=False, fontsize=8)
    ax[0, 1].plot(fns, [r['drift_y']*G.length*1e9 for r in rows], color=COLORS[1])
    ax[0, 1].set(xlabel='FN (nN)', ylabel='Lateral drift (nm)', title='(b) Coupled lateral drift')
    for a, channel in zip(ax[1], ['vertical', 'lateral']):
        a.plot(fns, [r[channel+'_drift_increment'] for r in rows], color=COLORS[0])
        a.axhline(0, linestyle='--', color=COLORS[2], linewidth=1)
        a.set(xlabel='FN (nN)', ylabel=r'$(V_{fixed}-V_{material})/G$',
              title='(c) Vertical signal change from drift' if channel == 'vertical' else '(d) Lateral signal change from drift')
    save(fig, '06_fixed_beam_drift_and_crosstalk')
    mapped = cantilever_loads(1e-7, 0, 3e-8, HEIGHT, G, PRELOAD)
    z = mapped['z']; surface = CPTransport(z, G, sensitivity=True)
    residual_rows = []
    for xx in np.unique(np.r_[np.linspace(-.5, -.25, 40), np.linspace(-.25, .5, 30)]):
        for yy in [0., .08]:
            state = surface.evaluate(xx, yy)
            reverse = surface.evaluate(xx, yy, path='vu')
            rr = compatibility(xx, z, G, boundary_mode='cantilever_cp', y=yy)
            residual_rows.append(dict(x=xx, y=yy, **rr,
                                      **root_layer_balance_residual(xx, yy, mapped, G),
                                      path_normal_angle_rad=angle(state['normal'], reverse['normal']),
                                      path_position_difference_m=np.linalg.norm(state['position']-reverse['position']),
                                      metric_transport_error=state['metric_error'],
                                      coordinate_connection_defect=state['coordinate_connection_defect'],
                                      transport_embedding_normal_angle=state['transport_embedding_normal_angle']))
    table('root_layer_and_compatibility.csv', residual_rows)
    # Independent forward central differences of the COMPLETE ray calculation.
    kw = dict(x=X, y=Y, g=G, boundary_mode='cantilever_cp', ray_mode='space_fixed')
    state = forward(z, sensitivity=True, **kw)
    hh = 5e-6
    fd = np.column_stack([(forward(z+np.eye(4)[j]*hh, **kw)['signal']-
                           forward(z-np.eye(4)[j]*hh, **kw)['signal'])/(2*hh) for j in range(4)])
    jac_error = float(np.max(abs(fd-state['jacobian'])))
    # Actual small-spot configuration is a parameter example, not a measurement.
    typical = Optics(distance=.03, waist=.0005, roll_deg=3., aperture_half_width=.0015)
    typical_state = force_forward(1e-7, 3e-8, g=Geometry(), optics=typical)
    return dict(max_intersection_residual=max(r['intersection_residual'] for r in rows),
                example_drift_at_last_scan_point=rows[-1], total_jacobian_max_abs_fd_error=jac_error,
                residual_maxima={key: max(abs(r[key]) for r in residual_rows) for key in
                                 ['gauss', 'connection_curvature_norm', 'path_normal_angle_rad',
                                  'path_position_difference_m', 'metric_transport_error',
                                  'root_layer_balance_residual', 'shear_twist_balance_source',
                                  'transport_embedding_normal_angle']},
                shear_twist_source_bound_N_per_m2=mapped['shear_twist_source_bound_N_per_m2'],
                shear_twist_source_bound_dimensionless=mapped['shear_twist_source_bound_dimensionless'],
                typical_optics_example=dict(geometry=Geometry().__dict__, optics=typical.__dict__,
                                            signal=typical_state['signal'],
                                            captured_power_fraction=typical_state['captured_power_fraction'],
                                            aperture_warning=typical_state['aperture_warning'],
                                            saturation_warning=typical_state['saturation_warning']))


def integrated_curvature(p, qq, qm, s=.9):
    if abs(p) < 1e-8:
        return qq*s*(2-s)/2+qm*s
    k = np.sqrt(p+0j)
    return ((qm*np.sin(k*s)/k+qq*(np.cos(k*(1-s))-np.cos(k))/p)/np.cos(k)).real


def regime_map():
    print('Stage 2: physical load scales and thermal-preload regime map...', flush=True)
    rows = []
    for category, h, alpha, force, fl, pth in [
        ('standard_silicon', 1e-6, 12, 1e-9, 0, 0),
        ('standard_silicon', 1e-6, 12, 1e-7, 0, 0),
        ('standard_silicon', 1e-6, 12, 1e-6, 0, 0),
        ('ultrathin', .4e-6, 12, 1e-7, 0, 0),
        ('ultrathin', .3e-6, 12, 1e-7, 0, 0),
        ('ultrathin', .2e-6, 12, 1e-7, 0, 0),
        ('high_tilt_friction', .3e-6, 45, 1e-7, 3e-8, 0),
        ('SThM_equivalent_preload', .3e-6, 12, 1e-8, 0, .1e-6),
        ('SThM_equivalent_preload', .3e-6, 12, 1e-8, 0, .5e-6),
        ('SThM_equivalent_preload', .3e-6, 12, 1e-8, 0, 1.5e-6),
    ]:
        g = replace(Geometry(), thickness=h, mount_deg=alpha)
        m = cantilever_loads(force, fl, .3*force, HEIGHT, g, pth)
        p, qq, qm, ti = m['z']
        valid = p < np.pi**2/4
        theta0 = integrated_curvature(0, qq, qm)
        theta = integrated_curvature(p, qq, qm) if valid else np.nan
        pred = None
        if valid and abs(theta) < .3:
            try:
                pred = force_forward(force, .3*force, fl=fl, thermal_preload=pth, g=g)
            except ValueError:
                pass
        rows.append(dict(category=category, thickness_um=h*1e6, mount_deg=alpha,
                         FN_N=force, FL_N=fl, thermal_preload_N=pth,
                         p=p, qQ=qq, qM=qm, t_infinity=ti, below_first_pole=valid,
                         reduced_bending_angle=theta,
                         compression_amplification_fraction=abs(theta/theta0-1) if valid else np.nan,
                         signal_simulated=pred is not None,
                         predicted_vertical=pred['signal'][0] if pred else np.nan,
                         predicted_lateral=pred['signal'][1] if pred else np.nan))
    table('physical_regimes.csv', rows)
    hs = np.linspace(.18, 1., 85)
    alphas = np.linspace(5, 60, 75)
    pressure = np.empty((len(alphas), len(hs)))
    amplification = pressure.copy()
    for i, alpha in enumerate(alphas):
        for j, h in enumerate(hs):
            g = replace(Geometry(), thickness=h*1e-6, mount_deg=alpha)
            z = cantilever_loads(1e-7, 0, 3e-8, HEIGHT, g)['z']
            pressure[i, j] = z[0]
            amplification[i, j] = abs(integrated_curvature(z[0], z[1], z[2])/integrated_curvature(0, z[1], z[2])-1) if z[0] < np.pi**2/4 else np.nan
    thermal = np.linspace(0, 1.5, 70)
    pt = np.empty((len(thermal), len(hs)))
    for i, pth in enumerate(thermal):
        for j, h in enumerate(hs):
            g = replace(Geometry(), thickness=h*1e-6)
            pt[i, j] = cantilever_loads(1e-8, 0, 0, HEIGHT, g, pth*1e-6)['z'][0]
    np.savez(RES/'physical_regime_map.npz', thickness_um=hs, mount_deg=alphas,
             pressure=pressure, pressure_amplification=amplification, thermal_preload_uN=thermal, thermal_pressure=pt)
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    im = ax[0, 0].pcolormesh(hs, alphas, pressure, shading='auto', cmap='viridis')
    fig.colorbar(im, ax=ax[0, 0], label='p')
    ax[0, 0].set(xlabel='Thickness (um)', ylabel='Mount angle (deg)', title='(a) Contact load: FN = 100 nN, FL = 0')
    im = ax[0, 1].pcolormesh(hs, alphas, amplification*100, shading='auto', cmap='magma')
    fig.colorbar(im, ax=ax[0, 1], label='Bending amplification (%)')
    ax[0, 1].set(xlabel='Thickness (um)', ylabel='Mount angle (deg)', title='(b) Pressure sensitivity of reduced bending')
    im = ax[1, 0].pcolormesh(hs, thermal, np.minimum(pt, 5), shading='auto', cmap='viridis')
    ax[1, 0].contour(hs, thermal, pt, levels=[np.pi**2/4], colors='white', linewidths=1.5)
    fig.colorbar(im, ax=ax[1, 0], label='p (color capped at 5)')
    ax[1, 0].set(xlabel='Thickness (um)', ylabel='Equivalent thermal preload (uN)', title='(c) White contour: reduced branch pole')
    for color, category in zip(COLORS, ['standard_silicon', 'ultrathin', 'high_tilt_friction', 'SThM_equivalent_preload']):
        selected = [r for r in rows if r['category'] == category and r['below_first_pole']]
        ax[1, 1].scatter([r['p'] for r in selected], [r['compression_amplification_fraction']*100 for r in selected],
                         color=color, label=category.replace('_', ' '), s=36)
    ax[1, 1].set(xscale='log', yscale='log', xlabel='p', ylabel='Bending amplification (%)', title='(d) Physical example cases, not measurements')
    ax[1, 1].legend(frameon=False, fontsize=7)
    save(fig, '07_physical_regime_map')
    # Thermal preload closure is an explicit scenario, not inferred from heating.
    restraint, expansion, delta_t = .001, 2.6e-6, 50.
    thermal_example = restraint*G.young_3d*G.thickness*G.width*expansion*delta_t
    return dict(cases=rows, thermal_scenario=dict(restraint_fraction=restraint, thermal_expansion_per_K=expansion,
                                                 temperature_rise_K=delta_t, equivalent_preload_N=thermal_example,
                                                 assumptions='centroidal linear axial restraint; no bilayer heat/bending model'))


def independent_blind_inversion(plate):
    print('Stage 2: independent-plate blind wedge signals and constrained inverses...', flush=True)
    rng = np.random.default_rng(20261112)
    sigma, theta, mu = 1e-5, 15., .25
    baseline = force_forward(0, 0, g=G, thermal_preload=PRELOAD, sensitivity=True, x=X, y=Y)
    j0 = baseline['force_jacobian'][:, [0, 2]]
    rows, logs = [], []
    for n in [4e-8, 6e-8, 8e-8, 1e-7]:
        for direction in [-1, 1]:
            true = wedge_loads(n, mu, theta, direction)
            sol = plate.solve(true['fn'], ft=true['ft'], thermal_preload=PRELOAD)
            case = len(rows)
            save_solution(f'blind_case_{case:02d}', sol)
            independent = sol.optical_signal(x=X, y=Y, optics=O)
            perturb = rng.normal(0, sigma, 2)
            measured = independent['signal']+perturb
            # Baselines all use the same CP prior and known thermal preload;
            # no blind plate sample is used to fit a calibration coefficient.
            diag = (measured-baseline['signal'])/np.diag(j0)
            linear = np.linalg.solve(j0, measured-baseline['signal'])
            nonlinear = constrained_inverse(measured, G, O, x=X, y=Y,
                                             thermal_preload=PRELOAD, initial=linear/1e-7,
                                             sigma=sigma, constraint='known_fl')
            wedge = constrained_inverse(measured, G, O, x=X, y=Y,
                                         thermal_preload=PRELOAD, initial=(.6, .3),
                                         sigma=sigma, constraint='wedge', wedge_angle_deg=theta,
                                         direction=direction)
            row = dict(case=case, normal_reaction_N=n, true_mu=mu, scan_direction=direction,
                       wedge_angle_deg=theta, true_FN_N=true['fn'], true_FT_N=true['ft'],
                       true_signed_friction_N=true['friction'],
                       plate_vertical=independent['signal'][0], plate_lateral=independent['signal'][1],
                       noise_vertical=perturb[0], noise_lateral=perturb[1],
                       measured_vertical=measured[0], measured_lateral=measured[1],
                       plate_equilibrium_residual=sol.log[-1]['relative_residual'],
                       plate_intersection_residual=independent['intersection_residual'],
                       nonlinear_success=nonlinear['success'], wedge_success=wedge['success'],
                       nonlinear_condition=nonlinear['condition'], wedge_condition=wedge['condition'],
                       nonlinear_at_bounds=nonlinear['at_bounds'], wedge_at_bounds=wedge['at_bounds'],
                       nonlinear_FN_N=nonlinear['fn'], nonlinear_FT_N=nonlinear['ft'],
                       wedge_FN_N=wedge['fn'], wedge_FT_N=wedge['ft'],
                       fitted_wedge_mu=wedge['parameters'][1],
                       diagonal_FN_N=diag[0], diagonal_FT_N=diag[1],
                       linear_FN_N=linear[0], linear_FT_N=linear[1])
            th = np.deg2rad(theta)
            for method in ['diagonal', 'linear', 'nonlinear', 'wedge']:
                fn, ft = row[method+'_FN_N'], row[method+'_FT_N']
                row[method+'_signed_friction_N'] = -(ft*np.cos(th)+fn*np.sin(th))
            rows.append(row)
            for item in sol.log:
                logs.append(dict(case=case, **item))
            print(f'  blind case {case+1}/8: plate residual {sol.log[-1]["relative_residual"]:.2e}', flush=True)
    table('independent_blind_wedge.csv', rows)
    table('blind_plate_newton_log.csv', logs)
    metrics = {}
    for method in ['diagonal', 'linear', 'nonlinear', 'wedge']:
        metrics[method] = {key+'_RMSE_N': float(np.sqrt(np.mean([(r[method+'_'+key+'_N']-r['true_'+key+'_N'])**2 for r in rows])))
                           for key in ['FN', 'FT', 'signed_friction']}
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for direction, style in [(-1, '--'), (1, '-')]:
        selected = [r for r in rows if r['scan_direction'] == direction]
        ns = [r['normal_reaction_N']*1e9 for r in selected]
        ax[0, 0].plot(ns, [-r['diagonal_FT_N']*1e9 for r in selected], style, color=COLORS[0],
                       label=f'Raw lateral estimate, scan {direction:+d}')
        ax[0, 0].plot(ns, [r['true_signed_friction_N']*1e9 for r in selected], style, color='black',
                       label=f'True friction, scan {direction:+d}')
        ax[0, 1].plot(ns, [r['wedge_signed_friction_N']*1e9 for r in selected], style, color=COLORS[2],
                       label=f'Wedge inverse, scan {direction:+d}')
        ax[0, 1].plot(ns, [r['true_signed_friction_N']*1e9 for r in selected], style, color='black',
                       label=f'True friction, scan {direction:+d}')
    ax[0, 0].set(xlabel='Surface-normal reaction N (nN)', ylabel='Signed lateral/friction estimate (nN)',
                 title='(a) Wedge slope contaminates raw lateral force')
    ax[0, 1].set(xlabel='Surface-normal reaction N (nN)', ylabel='Signed friction (nN)',
                 title='(b) Constrained reconstruction; bias is retained')
    for a in ax[0]:
        a.legend(frameon=False, fontsize=7)
    labels = ['Diagonal', 'Full linear', 'Nonlinear', 'Wedge']
    for a, key, title in [(ax[1, 0], 'FN', '(c) Normal-force error on independent data'),
                           (ax[1, 1], 'FT', '(d) Lateral-force error on independent data')]:
        vals = [metrics[k][key+'_RMSE_N']*1e9 for k in ['diagonal', 'linear', 'nonlinear', 'wedge']]
        a.bar(labels, vals, color=COLORS)
        a.set(ylabel='RMSE (nN)', title=title)
    save(fig, '08_wedge_grating_cross_model_inversion')
    return dict(source='independently_solved_2D_FvK_plate', number_of_cases=len(rows),
                random_seed=20261112, signal_noise_std=sigma, wedge_angle_deg=theta, true_mu=mu,
                blind_mesh=[plate.nx, plate.ny], metrics=metrics,
                all_nonlinear_solvers_succeeded=all(r['nonlinear_success'] and not r['nonlinear_at_bounds'] for r in rows),
                all_wedge_solvers_succeeded=all(r['wedge_success'] and not r['wedge_at_bounds'] for r in rows),
                max_plate_equilibrium_residual=max(r['plate_equilibrium_residual'] for r in rows),
                fitted_wedge_mu_range=[min(r['fitted_wedge_mu'] for r in rows), max(r['fitted_wedge_mu'] for r in rows)],
                notes='Calibration coefficients from CP prior only. No fitted correction to independent blind plate data.')


def report(summary):
    b, d, inv = summary['benchmark'], summary['fixed_beam'], summary['independent_inverse']
    convergence = '\n'.join(f"| {r['nx']}×{r['ny']} | {r['ndof']} | {r['w_laser_m']*1e6:.9f} | {r['normal_angle_to_finest_rad']:.6e} | {r['final_relative_equilibrium_residual']:.6e} |" for r in b['mesh_convergence'])
    discrepancy = '\n'.join(f"| {r['model']} | {r['normal_angle_error_rad']*1e3:.6f} | {r['vertical_error']:.6e} | {r['lateral_error']:.6e} | {r['drift_x_error']*G.length*1e6:.6f} |" for r in b['model_discrepancy'])
    inverse = '\n'.join(f"| {method} | {mm['FN_RMSE_N']*1e9:.6f} | {mm['FT_RMSE_N']*1e9:.6f} | {mm['signed_friction_RMSE_N']*1e9:.6f} |" for method, mm in inv['metrics'].items())
    maxima = '\n'.join(f'| {k} | {v:.9e} |' for k, v in d['residual_maxima'].items())
    cases = '\n'.join(f"| {r['category']} | {r['thickness_um']:.1f} | {r['mount_deg']} | {r['FN_N']*1e9:.1f} | {r['thermal_preload_N']*1e6:.2f} | {r['p']:.6f} | {r['below_first_pole']} |" for r in summary['physical_regimes']['cases'])
    text = f'''# 第二阶段：实际运行结果与独立二维基准

由 `stage2_demo.py` 自动根据本次真实求解生成；固定随机种子 20261112。全部为合成/数值基准，没有硬件实验或外部 FEM 数据。

## 1. 运行范围和科学结论

原 A3 API 默认保持 `strip_a3 + material_tracking`。第二阶段新增 `cantilever_eq`、`cantilever_cp`、空间固定入射光束、全导数 Jacobian、三类接触/预载约束反演。独立板求解器采用 C1 BFS 弯曲单元和 Q2 面内位移，真实最小化 FvK 拉伸/弯曲总势能；自由长边条件由变分自然产生，不代入 CP 曲率或扭转公式。

当前 CP、有效刚度插值与指数根部层是**待独立验证的降阶假设**；独立板是小应变、适中转角的 FvK 模型，不能替代任意转角的几何精确壳或真实实验。实现和报告已经完成数值闭环；是否达到仪器级精度必须看下列独立误差，不能以求解器残差替代模型准确度。

本报告已在第三阶段统一右手系后重新运行，唯一物理约定为 r_tip×f 的 v 分量 +HP，CP 和独立板施加相同力矩。旧 −HP 结果仅保存在 `archive/stage2_before_stage3/`，不再是可选物理模型。下列数字不能与旧约定结果混用。

## 2. 三级网格收敛

参考参数：L=150 μm，W=30 μm，h=0.3 μm，E=169 GPa，ν=0.22，α=12°，H=10 μm；FN=100 nN，FL=0，FT=30 nN，独立给定质心热轴向预载 Pth=0.1 μN。名义照射点 (x,y)=({X},{Y})；默认光路 D=30 mm、w=20 mm，为不饱和机制演示。

| 网格 | 自由 DOF | 固定光束处高度/μm | 法向相对最细网格误差/rad | 最终平衡相对残差 |
|---|---:|---:|---:|---:|
{convergence}

原始每步 Newton 日志见 `results/stage2/mesh_newton_log.csv`，完整系数见 `convergence_*x*.npz`。表中最细网格误差零是参考定义，不表示连续解误差为零。三级网格证明本例的逐步稳定，不构成所有工况的普适离散误差界；端部集中力/力矩仍有局部应力奇异性。

## 3. 跨模型误差

与最细独立板、同一载荷和同一空间固定光路比较：

| 模型 | 法向角误差/mrad | 纵向归一化信号偏差 | 横向归一化信号偏差 | 纵向光斑漂移偏差/μm |
|---|---:|---:|---:|---:|
{discrepancy}

条带使用 q_strip=γB[(3−2x_laser)qQ/4+qM]、p_strip=γB p，把物理刚度换算清楚。它仍没有悬臂剪力分布或全宽夹持，不能因激光点等效斜率接近就称其整梁正确。图 05 同时展示位移、法向和网格收敛。

## 4. 固定光束、全导数与残差

扫描最大无量纲水平求交残差：{d['max_intersection_residual']:.9e}。完整射线求交与反射 QPD 的变分 Jacobian 对独立中心差分的最大绝对误差：{d['total_jacobian_max_abs_fd_error']:.9e}（中心差分步长 5×10⁻⁶）。采用 dense longitudinal output、横向矩阵指数及 Frechet 导数；没有对完整正模型作差分来充当解析灵敏度。

存在 Ω≠0 时，uv 路径定义的嵌入实际切向量与联络输运切向量不同。Newton 和隐函数定理使用**实际 uv 嵌入导数**，法向使用连续输运代理，并明确报告该法向与嵌入几何法向的角差。直接把 F Cx 当成两者共同的精确导数会导致假雅可比。数据文件保留这种缺陷，根部区域未从残差扫描中剔除。

参考载荷，在 x∈[−0.5,0.5]、y∈{{0,0.08}} 的实际采样最大绝对值：

| 指标 | 最大值（按变量命名单位） |
|---|---:|
{maxima}

剪扭交叉源项的全域解析上界为 2|Σ||t∞|/L={d['shear_twist_source_bound_N_per_m2']:.9e} N/m²；按 B/L³ 归一化为 {d['shear_twist_source_bound_dimensionless']:.9e}。这里只界定被忽略的平衡方程源项，**不是挠度或力反演误差上界**。根部高阶 t‴y 项及度量过渡的残差另列在 `root_layer_and_compatibility.csv`，没有通过剪扭源项上界掩盖它们。

## 5. 物理参数域

| 场景 | h/μm | α/deg | FN/nN | Pth/μN | p | 首极点下方 |
|---|---:|---:|---:|---:|---:|---|
{cases}

图 07 的压力放大显著度定义为 |θ(p)/θ(0)−1|，是给定降阶曲率的弯曲响应放大率，**不是实测串扰百分比**。实际 QPD 输出对通过首极点检查且估算转角<0.3 rad 的选定案例另行模拟。p<π²/4 仅为本约化分支限制；单侧梁稳定性、扭转失稳与真实二维板稳定性还需独立分析。

热预载是输入约束，不是加热必然产生的力。例如仅在“轴向约束比例 0.001、αT=2.6×10⁻⁶/K、ΔT=50 K、线性质心膨胀”假设下，本例得到 Pth={summary['physical_regimes']['thermal_scenario']['equivalent_preload_N']:.9e} N。未建双材料热弯曲、接触热膨胀反馈或温度场。

`typical_optics_example` 给出 w=0.5 mm、D=30 mm、半口径 1.5 mm、探测器转角 3° 的参数示例。第三阶段已升级为有限口径和象限间隙的实际高斯积分读出；没有实际仪器参数时，该例仍不是实测配置。

## 6. 独立板盲测反演与斜面正反扫

共 {inv['number_of_cases']} 个独立板案例，网格 {inv['blind_mesh'][0]}×{inv['blind_mesh'][1]}，斜面 θ={inv['wedge_angle_deg']}°，μ={inv['true_mu']}，N=40、60、80、100 nN，正反扫描方向 ±1。两通道加独立高斯噪声 σ={inv['signal_noise_std']:.1e}。每个干净信号由独立板平衡解、该板实际几何法向和独立板固定光束交点计算。CP 反演没有读取板位移系数、真实载荷或用这些盲测点拟合校准因子。

对角、完整线性 Jacobian 和非线性方法均使用相同 CP 先验和已知质心热预载；前两种校准取零接触力工作点。wedge 方法额外使用斜面角和扫描方向，未知为 N、μ；另实现 known_fn、axial 约束并以独立测试校验参数变换。

| 方法 | FN RMSE/nN | FT RMSE/nN | 有符号摩擦力 RMSE/nN |
|---|---:|---:|---:|
{inverse}

非线性局部解全部成功且未触边：{inv['all_nonlinear_solvers_succeeded']}；wedge 解全部成功且未触边：{inv['all_wedge_solvers_succeeded']}。板盲测最大相对平衡残差 {inv['max_plate_equilibrium_residual']:.9e}。反演 μ 范围 [{inv['fitted_wedge_mu_range'][0]:.6f},{inv['fitted_wedge_mu_range'][1]:.6f}]，真实 μ=0.25；任何系统偏差必须作为模型偏差保留，不归因于求解器未收敛或人为删掉。

图 08 展示原始横向估计受斜面法向分量污染、约束反演后的正反向摩擦环和残余误差。曲线没有被强制贴合真值；是否优于线性方法以本表为准，不能把校正了几何投影等同于消除了全部伪信号。

## 7. 复现与交付范围

```bash
.venv/bin/python -m pytest -q
.venv/bin/python run_demo.py
```

一键脚本先重现第一阶段，再求第二阶段。生成 `figures/05_*.png` 至 `08_*.png` 及可编辑 SVG，原始 CSV/NPZ/JSON 位于 `results/stage2/`。`results/summary.json` 保留第一阶段键并新增 `stage2`；Newton 日志保留所有实际迭代，NPZ 含几何、载荷、系数和单元定义。

本阶段产出了可检查的独立数值闭环，尚未获得真实 AFM/SThM 实验验证。模型偏差、FvK 转角限制、有效刚度/边界层假设、固定材料点代理法向、符号约定以及截光模型限制均显式保留；不能仅凭测试通过或合成闭环宣称仪器级绝对力准确度。
'''
    (ROOT/'docs/04_二阶段数值与独立基准结果.md').write_text(text)


def run_stage2():
    RES.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    plate, benchmark = benchmark_comparison()
    drift = fixed_beam_scan()
    physical = regime_map()
    inverse = independent_blind_inversion(plate)
    summary = dict(status='independent_numerical_validation_no_hardware_data',
                   geometry=G.__dict__, optics=O.__dict__, nominal_laser=[X, Y],
                   tip_height=HEIGHT, thermal_preload=PRELOAD,
                   moment_convention='cross_product', benchmark=benchmark, fixed_beam=drift,
                   physical_regimes=physical, independent_inverse=inverse,
                   elapsed_seconds=time.perf_counter()-start)
    summary = clean(summary)
    (RES/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    report(summary)
    print('Stage 2 cross-model RMSE (N): '+json.dumps(inverse['metrics']), flush=True)
    return summary
