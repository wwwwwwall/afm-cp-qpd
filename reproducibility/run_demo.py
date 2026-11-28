"""Reproduce all three numerical stages. All observations are synthetic."""
from pathlib import Path
import csv
import hashlib
import json
import platform
import time
import numpy as np
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cpqpd.cp_qpd import (Geometry, Optics, forward, reconstruct, inverse_known_p,
                        compatibility)

ROOT = Path(__file__).resolve().parent
RESULTS, FIGURES = ROOT/'results', ROOT/'figures'
for directory in [RESULTS, FIGURES]:
    directory.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': .18,
                     'savefig.dpi': 190, 'figure.constrained_layout.use': True})
G, O = Geometry(), Optics()
COLORS = ['#2463A5', '#1C987C', '#D47726']


def save_table(name, rows):
    with (RESULTS/name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def savefig(fig, name):
    fig.savefig(FIGURES/(name+'.png'))
    fig.savefig(FIGURES/(name+'.svg'))
    plt.close(fig)


def signal(p, q, t, y=0, optics=O):
    return forward([p, q, t], y=y, optics=optics)['signal']


def crosstalk():
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 7.6))
    twists = np.linspace(-.12, .12, 31)
    for color, y in zip(COLORS, [-.08, 0., .08]):
        vs = []
        for t in twists:
            vv = signal(0, 0, t, y)
            vs.append(vv[0]); rows.append(dict(case='pure_twist', p=0., q=0., t=t,
                                               y_over_L=y, vertical=vv[0], lateral=vv[1]))
        axes[0, 0].plot(twists, vs, color=color, label=f'v = {y*G.length*1e6:+.0f} um')
    axes[0, 0].set(title='(a) Twist leaks into vertical channel', xlabel=r'Twist $t=\tau L$',
                   ylabel=r'Normalized $V_{vert}/G$')
    axes[0, 0].legend(frameon=False)

    ps = np.linspace(0, 6, 25)
    pure = []
    for p in ps:
        vv = signal(p, 0, .08, .06)
        pure.append(vv[0]); rows.append(dict(case='pure_twist_compression', p=p, q=0., t=.08,
                                            y_over_L=.06, vertical=vv[0], lateral=vv[1]))
    pure = np.array(pure)
    axes[0, 1].plot(ps, (pure-pure[0])*1e6, color=COLORS[0])
    axes[0, 1].set(title='(b) Pure-twist pressure effect is small', xlabel=r'Compression $p=PL^2/(BW)$',
                   ylabel=r'Change in $V_{vert}/G$ ($10^{-6}$)')
    for color, y in zip(COLORS, [-.08, 0., .08]):
        leakage = []
        for p in ps:
            vv = signal(p, .06, .08, y)
            baseline = signal(p, .06, 0, y)
            leakage.append(vv[0]-baseline[0])
            rows.append(dict(case='mixed', p=p, q=.06, t=.08, y_over_L=y,
                             vertical=vv[0], lateral=vv[1]))
        axes[1, 0].plot(ps, leakage, color=color, label=f'v = {y*G.length*1e6:+.0f} um')
    axes[1, 0].set(title='(c) Increment from twist on bent background',
                   xlabel=r'Compression $p$', ylabel=r'$[V_{vert}(t)-V_{vert}(0)]/G$')
    axes[1, 0].legend(frameon=False, loc='center left', fontsize=8)
    qs = np.linspace(-.10, .10, 25)
    conditions = [(0., 0., 'Symmetric optics, no twist'),
                  (3., 0., 'Detector roll = 3 deg'),
                  (0., .08, 'Twist background t = 0.08')]
    for color, (roll, t, label) in zip(COLORS, conditions):
        op = Optics(roll_deg=roll)
        baseline = signal(3, 0, t, 0., op)[1]
        yy = []
        for q in qs:
            vv = signal(3, q, t, 0., op)
            yy.append(vv[1]-baseline)
            rows.append(dict(case=label, p=3., q=q, t=t, y_over_L=0., vertical=vv[0], lateral=vv[1]))
        axes[1, 1].plot(qs, yy, color=color, label=label)
    axes[1, 1].set(title='(d) Bending-to-lateral leakage needs asymmetry',
                   xlabel=r'Bending $q=ML/(BW)$', ylabel=r'$[V_{lat}(q)-V_{lat}(0)]/G$')
    axes[1, 1].legend(frameon=False, fontsize=8)
    savefig(fig, '01_crosstalk')
    save_table('crosstalk_scan.csv', rows)
    return {'pure_twist_compression_vertical_range': float(np.ptp(pure))}


def inversion():
    rng = np.random.default_rng(20261112)
    p, y, noise = 3., .06, 1e-4
    ref = forward([p, 0, 0], y=y, sensitivity=True)
    j0 = ref['jacobian'][:, 1:]
    rows = []
    for q in [-.07, .025, .08]:
        for t in [-.09, -.025, .05, .10]:
            target = signal(p, q, t, y)+rng.normal(0, noise, size=2)
            diag = (target-ref['signal'])/np.diag(j0)
            linear = np.linalg.solve(j0, target-ref['signal'])
            fit = inverse_known_p(target, p, initial=linear, y=y, sigma=noise)
            rows.append(dict(p=p, y_over_L=y, true_q=q, true_t=t,
                             measured_vertical=target[0], measured_lateral=target[1],
                             diag_q=diag[0], diag_t=diag[1], linear_q=linear[0], linear_t=linear[1],
                             nonlinear_q=fit['qt'][0], nonlinear_t=fit['qt'][1],
                             success=fit['success'], at_bounds=fit['at_bounds'],
                             residual_norm=fit['residual_norm'], condition=fit['condition'], nfev=fit['nfev']))
    save_table('synthetic_inverse.csv', rows)
    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.2))
    summary = {}
    for channel, axis in zip(['q', 't'], ax):
        for color, key, label in zip(COLORS, ['diag', 'linear', 'nonlinear'],
                                     ['Diagonal calibration', 'Full constant Jacobian', 'Nonlinear inverse']):
            errors = np.array([r[key+'_'+channel]-r['true_'+channel] for r in rows])
            summary[key+'_rmse_'+channel] = float(np.sqrt(np.mean(errors**2)))
            axis.plot(np.arange(1, len(rows)+1), np.abs(errors)+1e-12, 'o-', ms=4, color=color, label=label)
        axis.set(yscale='log', xlabel='Synthetic case', ylabel=f'Absolute error in {channel}',
                 title=f'({"a" if channel == "q" else "b"}) Known compression; recover {channel}')
        axis.legend(frameon=False, fontsize=8)
    savefig(fig, '02_inverse_comparison')
    summary.update({'all_solvers_succeeded': all(r['success'] and not r['at_bounds'] for r in rows),
                    'number_of_synthetic_cases': len(rows), 'noise_std_normalized_signal': noise,
                    'random_seed': 20261112})
    return summary


def validity_and_jacobian():
    rows = []
    for t in np.linspace(.01, .18, 17):
        z = [3., .06, t]
        s = reconstruct(z, y=.08)
        ss = reconstruct(z, y=.08, path='vu')
        angle = np.arctan2(np.linalg.norm(np.cross(s['normal'], ss['normal'])),
                           s['normal']@ss['normal'])
        rows.append(dict(t=t, **compatibility(.4, z), path_normal_angle_rad=angle,
                         path_position_difference_m=np.linalg.norm(s['position']-ss['position']),
                         metric_transport_error=s['metric_error']))
    save_table('compatibility_scan.csv', rows)
    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.2))
    ax[0].plot([r['t'] for r in rows], [r['path_normal_angle_rad']*1e6 for r in rows], 'o-', color=COLORS[0])
    ax[0].set(xlabel=r'Twist $t=\tau L$', ylabel='Path difference in normal (urad)',
              title='(a) Approximation error must be monitored')
    z = np.array([3., .06, .08])
    s = forward(z, y=.06, sensitivity=True)
    j = s['jacobian']
    im = ax[1].imshow(j, cmap='RdBu_r', vmin=-np.max(abs(j)), vmax=np.max(abs(j)), aspect='auto')
    ax[1].set_xticks(range(3), [r'$p$', r'$q$', r'$t$'])
    ax[1].set_yticks(range(2), [r'$V_{vert}/G$', r'$V_{lat}/G$'])
    ax[1].set_title('(b) Local Jacobian: two outputs, three loads')
    ax[1].grid(False)
    for i in range(2):
        for k in range(3):
            ax[1].text(k, i, f'{j[i,k]:+.4f}', ha='center', va='center',
                        color='white' if abs(j[i,k]) > .5*np.max(abs(j)) else 'black')
    fig.colorbar(im, ax=ax[1], shrink=.8)
    savefig(fig, '03_validity_and_jacobian')
    _, singular_values, vh = np.linalg.svd(j, full_matrices=True)
    stack = np.vstack([forward(z, x=x, y=.06, sensitivity=True)['jacobian'] for x in [.15, .4]])
    stack_sv = np.linalg.svd(stack, compute_uv=False)
    base = compatibility(.4, z)
    s_alt = reconstruct(z, y=.06, path='vu')
    return {'example_z': z.tolist(), 'example_dimensional_parameters': G.dimensional(z),
            'example_signal': s['signal'].tolist(), 'example_normal': s['normal'].tolist(),
            'example_jacobian_dimensionless': j.tolist(), 'example_validity': base,
            'example_path_normal_angle_rad': float(np.arctan2(np.linalg.norm(np.cross(s['normal'], s_alt['normal'])), s['normal']@s_alt['normal'])),
            'two_channel_jacobian_singular_values': singular_values.tolist(),
            'unobservable_load_direction_pqt': vh[-1].tolist(),
            'two_spot_stacked_jacobian_singular_values': stack_sv.tolist(),
            'two_spot_dimensionless_condition': float(stack_sv[0]/stack_sv[-1])}


def geometry_figure():
    xs, ys = np.linspace(-.5, .5, 21), np.linspace(-.1, .1, 9)
    grid = np.empty((len(xs), len(ys), 3))
    z = [3., .06, .08]
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            grid[i, j] = reconstruct(z, x=x, y=y)['position']*1e6
    np.savez(RESULTS/'ribbon_path_reconstruction.npz', x_over_L=xs, y_over_L=ys,
             position_um=grid, pqt=z, integration_path='uv')
    fig = plt.figure(figsize=(10, 6.2))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(grid[:, :, 0], grid[:, :, 1], grid[:, :, 2], color='#81BBCC',
                    edgecolor='#346778', linewidth=.35, alpha=.8)
    s = reconstruct(z, y=.06)
    pos = s['position']*1e6
    ax.scatter(*pos, s=45, color='#D47726', label='Material laser point')
    ax.quiver(*pos, *s['normal'], length=13, color='#D47726', linewidth=2)
    ax.set(title='CP ribbon reconstruction along u then v\nPoint frame fixed; full AFM clamp not imposed')
    ax.set_xlabel('X (um)', labelpad=13)
    ax.set_ylabel('Y (um)', labelpad=13)
    ax.set_zlabel('Z (um)', labelpad=10)
    ax.tick_params(labelsize=8, pad=2)
    ax.set_box_aspect((3, 1, .6)); ax.view_init(24, -65)
    ax.legend(frameon=False, loc='upper right')
    ax.set_zlim(-9, 14)
    savefig(fig, '04_ribbon_reconstruction')


def main():
    start = time.perf_counter()
    print('Running synthetic crosstalk scan...', flush=True)
    summary = {'status': 'research_prototype_synthetic_only', 'date': '2026-11-12',
               'source_doi': '10.1103/kmfj-zd9v', 'geometry': G.__dict__, 'optics': O.__dict__}
    summary.update(crosstalk())
    print('Running known-compression inverse...', flush=True)
    summary['inverse'] = inversion()
    print('Checking metric compatibility and observability...', flush=True)
    summary.update(validity_and_jacobian())
    print('Rendering ribbon reconstruction...', flush=True)
    geometry_figure()
    from stage2_demo import run_stage2
    summary['stage2'] = run_stage2()
    from stage3_demo import run_stage3
    summary['stage3'] = run_stage3()
    summary['runtime'] = {'python': platform.python_version(), 'numpy': np.__version__,
                          'scipy': scipy.__version__, 'matplotlib': matplotlib.__version__,
                          'elapsed_seconds': time.perf_counter()-start}
    summary['source_pdf_sha256'] = hashlib.sha256((ROOT/'sources/cohen_2026_cp.pdf').read_bytes()).hexdigest()
    (RESULTS/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(summary['inverse'], indent=2), flush=True)
    print(f'Finished in {summary["runtime"]["elapsed_seconds"]:.1f} s. See figures/ and results/.')


if __name__ == '__main__':
    main()
