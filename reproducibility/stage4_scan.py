"""Actual quasi-static nonlinear FE trace/retrace trajectories, no interpolation."""
import json,copy
import numpy as np
from scipy.stats import t as student_t
from cpqpd.cp_qpd import Geometry,Optics,force_forward
from cpqpd.cantilever import wedge_loads
from cpqpd.plate_benchmark import PlateBenchmark
from stage4_support import (ROOT,RES,METHODS,config_ref,public_measurement,model_kw,jobs_run,join_truth,
                               metrics,save_state,restore,write_json,csv_write)


def profile(position_um):
    q=np.asarray(position_um)
    return 15*(.5*(1-np.tanh((q+1)/.15))-.5*(1+np.tanh((q-1)/.15)))


def colored_noise(n,dt,seed,white_sigma=1e-5,drift_rms=3e-5):
    rng=np.random.default_rng(seed);freq=np.fft.rfftfreq(n,dt);white=rng.normal(0,white_sigma,(n,2));drift=np.zeros_like(white)
    for axis in range(2):
        spec=rng.normal(size=len(freq))+1j*rng.normal(size=len(freq))
        spec[0]=0;spec[1:]/=np.sqrt(freq[1:]);spec[-1]=spec[-1].real
        d=np.fft.irfft(spec,n);d-=d.mean();d*=drift_rms/np.sqrt(np.mean(d*d));drift[:,axis]=d
    return white,drift


def loop_metrics(results,truth):
    rows=[]
    for method in sorted(set(r['method'] for r in results)):
        for trajectory in range(3):
            rr=[r for r in results if r['method']==method and r['trajectory']==trajectory]
            for pos in sorted(set(r['position_um'] for r in rr)):
                pair=[r for r in rr if r['position_um']==pos]
                if len(pair)!=2:raise ValueError('Trace/retrace registration failed')
                a=next(r for r in pair if r['direction']==1);b=next(r for r in pair if r['direction']==-1)
                if any(r['FN_N'] is None or r['FT_N'] is None for r in pair):
                    rows.append(dict(method=method,trajectory=trajectory,position_um=pos,status='missing_pair'));continue
                th=np.deg2rad(a['angle']);f1=-(a['FT_N']*np.cos(th)+a['FN_N']*np.sin(th));f2=-(b['FT_N']*np.cos(th)+b['FN_N']*np.sin(th))
                rows.append(dict(method=method,trajectory=trajectory,position_um=pos,status='ok',angle=a['angle'],
                    friction_halfwidth_N=(f1-f2)/2,friction_midline_N=(f1+f2)/2,
                    raw_laboratory_lateral_halfwidth_N=(a['FT_N']-b['FT_N'])/2,
                    true_halfwidth_N=70e-9*.25,true_midline_N=0.,
                    halfwidth_error_N=(f1-f2)/2-70e-9*.25,midline_error_N=(f1+f2)/2))
    return rows


def scan(workers):
    from cpqpd.cli import analyze
    g=Geometry();op=Optics(waist=.0005,distance=.03,aperture_half_width=.0015,quadrant_gap=30e-6,roll_deg=3)
    grid=np.linspace(-3,3,21);angles=profile(grid);base=dict(geometry=g.__dict__,optics=op.__dict__,x=.35,y=.035,preload=0.,tip_height=1e-5)
    cache={};states=[];plate=PlateBenchmark(g,24,8)
    # Each node is a fresh static equilibrium; no interpolated sample is called FE.
    for direction in [1,-1]:
        order=range(21) if direction==1 else range(20,-1,-1)
        for j in order:
            path=RES/'states'/f'scan_dir{direction:+d}_node{j:02d}.npz'
            if path.exists():sol=restore(path,cache)
            else:
                f=wedge_loads(70e-9,.25,float(angles[j]),direction)
                sol=plate.solve(f['fn'],ft=f['ft']);save_state(path,sol)
            state=sol.optical_signal(x=.35,y=.035,optics=op)
            states.append(dict(node=j,position_um=float(grid[j]),angle=float(angles[j]),direction=direction,
                               source=str(path.relative_to(ROOT)),clean_signal=state['signal'].tolist(),quadrant_currents=state['quadrant_currents'].tolist(),
                               fn=sol.loads['fn'],ft=sol.loads['ft'],mu=.25,equilibrium_residual=sol.log[-1]['relative_residual']))
        print(f'Synthetic quasi-static scan direction {direction:+d}: 21 actual FE nodes solved.',flush=True)
    write_json(RES/'scan_static_truth.json',states)
    jobs=[];truth=[];measurements=[];raw=[];results=[];dt=.02
    matrix=np.array([[.8,.03],[-.02,.9]]);offset=np.array([.02,-.01])
    for trajectory in range(3):
        white,drift=colored_noise(len(states),dt,20261127+trajectory)
        for i,state in enumerate(states):
            ident=f'trajectory_{trajectory}_sample_{i:03d}';signal=np.array(state['clean_signal'])+white[i]+drift[i]
            voltage=np.linalg.solve(matrix,signal)+offset
            spec=dict(base,angle=state['angle'],direction=state['direction']);measurement=public_measurement(spec,signal)
            truth.append(dict(state,id=ident,trajectory=trajectory,time_s=i*dt))
            measurements.append(dict(id=ident,trajectory=trajectory,time_s=i*dt,position_um=state['position_um'],direction=state['direction'],
                                     wedge_angle_deg=state['angle'],V_vert=voltage[0],V_lat=voltage[1],
                                     white_vertical=white[i,0],white_lateral=white[i,1],drift_vertical=drift[i,0],drift_lateral=drift[i,1]))
            raw.append({k:measurements[-1][k] for k in ['id','trajectory','time_s','position_um','direction','wedge_angle_deg','V_vert','V_lat']})
            for method in [*METHODS,'CP_baseline']:jobs.append(dict(id=ident,method=method,measurement=measurement,protocol='synthetic_quasi_static_scan'))
    # Same public observation flow and zero-load CP prior for both linear controls.
    cpzero=force_forward(0,0,g=g,optics=op,x=.35,y=.035,sensitivity=True)
    jac=cpzero['force_jacobian'][:,[0,2]];linear_results=[]
    for m in measurements:
        signal=matrix@(np.array([m['V_vert'],m['V_lat']])-offset)-cpzero['signal'];t=next(t for t in truth if t['id']==m['id'])
        for method in ['diagonal','constant_J']:
            force=signal/np.diag(jac) if method=='diagonal' else np.linalg.solve(jac,signal)
            th=np.deg2rad(m['wedge_angle_deg']);normal=force[0]*np.cos(th)-force[1]*np.sin(th)
            mu=-(force[0]*np.sin(th)+force[1]*np.cos(th))/(m['direction']*normal)
            linear_results.append(dict(id=m['id'],method=method,FN_N=float(force[0]),FT_N=float(force[1]),mu=float(mu),status='accepted',
                                       at_bounds=False,saturated=False,captured_power=None,singular_min=float(np.linalg.svd(jac*1e-7,compute_uv=False)[-1]),condition=float(np.linalg.cond(jac)),
                                       true_FN_N=t['fn'],true_FT_N=t['ft'],true_mu=.25))
    results=join_truth(jobs_run(jobs,workers),truth,jobs)+linear_results
    byid={r['id']:r for r in truth}
    for r in results:
        t=byid[r['id']];r.update(trajectory=t['trajectory'],position_um=t['position_um'],direction=t['direction'],angle=t['angle'],time_s=t['time_s'])
    # The actual CSV adapter processes only voltages and known surface angles.
    csvdir=RES/'synthetic_scan_interface';csvdir.mkdir(exist_ok=True)
    csv_write(csvdir/'synthetic_quasi_static_voltages.csv',raw)
    cfg=dict(description='SYNTHETIC QUASI-STATIC instrument configuration; not hardware',geometry=g.__dict__,optics=op.__dict__,
             tip_height_m=1e-5,laser_x=.35,laser_y=.035,wedge_angle_deg=0.,thermal_preload_N=0.,voltage_offset_V=offset.tolist(),
             normalized_signal_per_volt=matrix.tolist(),signal_noise_std=[1e-5,1e-5],moment_convention='cross_product',
             refinement=dict(compliance='../compact_standard.json'),warm_start=True)
    write_json(csvdir/'synthetic_instrument.json',cfg)
    adapter=analyze(csvdir/'synthetic_instrument.json',csvdir/'synthetic_quasi_static_voltages.csv',csvdir/'synthetic_reconstructed.csv')
    # Assess interface results separately; never overwrite batch truth with them.
    adapter_checks=[]
    for row in adapter:
        t=byid[row['id']];matched=next(r for r in results if r['id']==row['id'] and r['method']=='low_rank_calibrated')
        adapter_checks.append(dict(id=row['id'],status=row['status'],batch_status=matched['status'],
            FN_difference_N=float(row['FN_N'])-matched['FN_N'] if row['status']=='reconstructed' and matched['FN_N'] is not None else None,
            FT_difference_N=float(row['FT_N'])-matched['FT_N'] if row['status']=='reconstructed' and matched['FT_N'] is not None else None))
    loops=loop_metrics(results,truth);csv_write(RES/'synthetic_scan_loops.csv',loops)
    summaries={m:metrics([r for r in results if r['method']==m]) for m in sorted(set(r['method'] for r in results))}
    trajectory_metrics={m:[metrics([r for r in results if r['method']==m and r['trajectory']==j]) for j in range(3)] for m in summaries}
    intervals={}
    for m,rep in trajectory_metrics.items():
        vals=np.array([r['FT_RMSE'] for r in rep]);margin=float(student_t.ppf(.975,2)*np.std(vals,ddof=1)/np.sqrt(3))
        intervals[m]=dict(independent_technical_trajectories=3,FT_RMSE_mean=float(vals.mean()),FT_RMSE_mean_t95=[float(vals.mean()-margin),float(vals.mean()+margin)],
                          note='Technical trajectories on same physical profile; interval is not physical generalization uncertainty')
    write_json(RES/'scan_jobs.json',jobs);write_json(RES/'scan_truth.json',truth);write_json(RES/'scan_measurements_with_noise.json',measurements)
    write_json(RES/'scan_results.json',results);write_json(RES/'scan_metrics.json',summaries);write_json(RES/'scan_trajectory_uncertainty.json',intervals)
    write_json(RES/'scan_interface_comparison.json',adapter_checks)
    write_json(RES/'scan_protocol.json',dict(status='SYNTHETIC QUASI-STATIC, not hardware or dynamic feedback',positions_um=grid.tolist(),angles_deg=angles.tolist(),
         static_nodes_solved=42,interpolated_nodes=0,trajectories=3,samples_per_trajectory=42,dt_s=dt,N_control='70nN surface-normal reaction',
         friction='Coulomb mu0.25, trace/retrace direction±1',white_sigma=1e-5,drift_RMS=3e-5,drift_PSD='1/f above f_low=1/(42*dt), zero DC',
         drift_low_cutoff_Hz=1/(42*dt),seeds=[20261127,20261128,20261129],paired_positions='same node coordinate; retrace array reversed',
         voltage_transform=dict(matrix=matrix.tolist(),offset=offset.tolist()),true_forces_read_by_inverse=False))
