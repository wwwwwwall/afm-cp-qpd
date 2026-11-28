"""Recompute stage-four derived claims from primitive saved evidence."""
import json,tempfile
import numpy as np
from stage4_support import ROOT,RES,METHODS,restore,sha,csv_read,metrics,model_kw,jobs_run
from cpqpd.cp_qpd import Geometry,Optics,cantilever_loads,optical_readout,force_forward
from cpqpd.refined import RefinedSurface,Refinement,root_profile
from cpqpd.cantilever import torsion_decay,gamma_b,cantilever_curvature,intersect_fixed_beam


def close(a,b,atol=1e-12):np.testing.assert_allclose(a,b,atol=atol,rtol=2e-8)
def load(name):return json.loads((RES/name).read_text())


def linear_selection():
    from cpqpd.compressed import compress_linear
    selected=load('compression_selection.json')
    with tempfile.TemporaryDirectory() as folder:
        for label in ['thin','standard']:
            result=compress_linear(ROOT/f'results/stage3/linear_compliance_{label}.npz',__import__('pathlib').Path(folder)/f'{label}.json')
            assert result['selected']==selected[label]['selected']
            assert result['trials']==selected[label]['trials']
            # Absolute provenance paths can change when moving the project;
            # physical coefficients and the original frozen file hash cannot.
            generated=json.loads((__import__('pathlib').Path(folder)/f'{label}.json').read_text())
            frozen=load(f'compact_{label}.json')
            np.testing.assert_array_equal(generated['coefficients'],frozen['coefficients'])
            assert sha(RES/f'compact_{label}.json')==selected[label]['calibration_sha256']
    print('Linear-only dimension search and all 48 candidate diagnostics reproduced.',flush=True)


def boundary_fields(cache):
    from stage4_fields import field_at,reduced_field
    from stage4_support import config_ref
    sources=load('boundary_sources.json');fields=csv_read(RES/'boundary_plate_fields.csv');fresh={};sols={}
    for source in sources:
        assert sha(ROOT/source['file'])==source['sha256']
        sol=restore(ROOT/source['file'],cache);sols[source['case'],source['nx']]=sol
        rr=[r for r in fields if int(r['case'])==source['case'] and int(r['nx'])==source['nx']]
        vals=[]
        for row in rr:
            v=field_at(sol,float(row['s']));vals.append(v)
            for key,value in v.items():close(value,float(row[key]))
        fresh[source['case'],source['nx']]=vals
    # Mesh differences from freshly evaluated coefficient fields, not error CSV.
    for row in csv_read(RES/'boundary_mesh_convergence.csv'):
        case,nx=int(row['case']),int(row['nx']);a=fresh[case,nx];b=fresh[case,72];key=row['metric'];s=np.array([v['s'] for v in a]);g=sols[case,nx].plate.g
        if key=='normal_angle_rad':
            n=lambda v:np.array([v['normal_x'],v['normal_y'],v['normal_z']])
            e=np.array([np.arctan2(np.linalg.norm(np.cross(n(v),n(w))),n(v)@n(w)) for v,w in zip(a,b)])
        else:e=np.array([v[key]-w[key] for v,w in zip(a,b)])
        expected=[np.max(abs(e)),np.sqrt(np.mean(e*e)),np.max(abs(e[s<=2/torsion_decay(g)])),np.max(abs(e[(s>=.6)&(s<=.95)]))]
        close(expected,[float(row[k]) for k in ['max_abs','RMS','root_max_abs','working_max_abs']])
    # All reduced-field errors against the independently restored finest plate.
    errors=csv_read(RES/'boundary_model_errors.csv');surfaces={}
    for case in [0,1]:
        sol=sols[case,72];g=sol.plate.g;l=sol.loads;z=cantilever_loads(l['fn'],0,l['ft'],l['tip_height'],g,l['thermal_preload'])['z']
        for name in ['exponential','quartic',*METHODS]:
            cfg=Refinement(root_layer='exponential') if name=='exponential' else Refinement(root_layer='smooth') if name=='quartic' else config_ref(name,g)
            surfaces[case,name]=RefinedSurface(z,g,cfg)
        for row in [r for r in errors if int(r['case'])==case]:
            s=float(row['s']);rr=reduced_field(surfaces[case,row['model']],s,g);f=field_at(sol,s);n=np.array([f['normal_x'],f['normal_y'],f['normal_z']])
            angle=np.arctan2(np.linalg.norm(np.cross(rr['normal'],n)),rr['normal']@n)
            kind='exponential' if row['model']=='exponential' else 'smooth';_,fp,_,third,_=root_profile(s,torsion_decay(g),kind)
            fb=1-(1+torsion_decay(g)*s)*np.exp(-torsion_decay(g)*s);c=cantilever_curvature(s-.5,*z[:3]).real
            proxy=gamma_b(g)*(z[0]*(fb-1)*c+(z[3]*third+z[0]*fb*z[3]*fp)*.08)
            A=z[0]*(fb-1)*c;B=z[3]*third+z[0]*fb*z[3]*fp
            width_peak=gamma_b(g)*max(abs(A+B*g.width/(2*g.length)),abs(A-B*g.width/(2*g.length)))
            close(width_peak,float(row['root_balance_full_width_abs_peak']))
            close([rr['w_center_m']-f['w_center_m'],angle,rr['phi_edge_rad']-f['phi_edge_rad'],rr['twist_rate_per_m']-f['twist_rate_per_m'],rr['centerline_transverse_curvature_per_m']-f['centerline_transverse_curvature_per_m'],proxy],
                  [float(row[k]) for k in ['displacement_error_m','normal_angle_error_rad','phi_error_rad','twist_rate_error_per_m','transverse_curvature_error_per_m','root_balance_proxy']])
    for row in csv_read(RES/'boundary_laser_signal_errors.csv'):
        case=int(row['case']);x=float(row['x']);sol=sols[case,72];surface=surfaces[case,row['model']];g=sol.plate.g
        a=optical_readout(intersect_fixed_beam(surface,x,.04,g),x,.04,g,Optics())
        b=sol.optical_signal(x=x,y=.04)
        assert row['status']=='ok'
        close(a['signal']-b['signal'],[float(row['vertical_error']),float(row['lateral_error'])])
    # Spot-check full 2D map positions/normals at all meshes and boundaries.
    full=csv_read(RES/'boundary_full_position_normal_maps.csv')
    for row in full[::97]+full[-1:]:
        sol=sols[int(row['case']),int(row['nx'])];v=sol.evaluate(float(row['s'])-.5,float(row['y']))
        close(v['position'],[float(row[k]) for k in ['rX_m','rY_m','rZ_m']],atol=1e-18)
        close(v['normal'],[float(row[k]) for k in ['nX','nY','nZ']])
    print('All boundary sections, mesh differences, model errors and laser signals recomputed.',flush=True)


def uncertainty(confirmation,scan):
    saved=load('confirmation_bootstrap.json');rng=np.random.default_rng(20261128)
    for protocol in saved:
        for axis in ['FN','FT']:
            errors={m:np.array([r[axis+'_N']-r['true_'+axis+'_N'] for r in confirmation if r['method']==m and r['protocol']==protocol]) for m in METHODS}
            ix=rng.integers(0,16,(2000,16));draws={m:np.sqrt(np.mean(v[ix]**2,axis=1)) for m,v in errors.items()}
            for m,v in draws.items():close(np.percentile(v,[2.5,97.5]),saved[protocol][axis][m],atol=1e-22)
            close(np.percentile(draws['low_rank_calibrated']-draws['calibrated_refined'],[2.5,97.5]),saved[protocol][axis]['compact_minus_grid_RMSE'],atol=1e-22)
    from scipy.stats import t
    for m,v in load('scan_trajectory_uncertainty.json').items():
        a=np.array([metrics([r for r in scan if r['method']==m and r['trajectory']==i])['FT_RMSE'] for i in range(3)])
        d=t.ppf(.975,2)*a.std(ddof=1)/np.sqrt(3)
        close(a.mean(),v['FT_RMSE_mean'],atol=1e-22);close([a.mean()-d,a.mean()+d],v['FT_RMSE_mean_t95'],atol=1e-22)


def diagnostic_contributions(cache):
    from stage4_demo import contribution_audit
    # Recompute zero-load derivatives in-memory via a temporary output target.
    import stage4_demo
    with tempfile.TemporaryDirectory() as folder:
        original=stage4_demo.RES;stage4_demo.RES=__import__('pathlib').Path(folder)
        try:contribution_audit()
        finally:stage4_demo.RES=original
        assert (__import__('pathlib').Path(folder)/'zero_load_signal_contributions.csv').read_bytes()==(RES/'zero_load_signal_contributions.csv').read_bytes()
    for row in csv_read(RES/'finite_load_signal_contributions.csv'):
        from stage4_support import config_ref
        label=row['geometry'];g=Geometry(thickness=.3e-6 if label=='thin' else 1e-6);op=Optics(waist=.02 if label=='thin' else .0005,aperture_half_width=.0015,quadrant_gap=30e-6,roll_deg=3)
        base=force_forward(1e-7,3e-8,g=g,optics=op,boundary_mode='cantilever_refined',thermal_preload=1e-7)
        full=force_forward(1e-7,3e-8,g=g,optics=op,boundary_mode='cantilever_refined',thermal_preload=1e-7,refinement=config_ref(row['method'],g));i=int(row['channel'])
        p=optical_readout({**base,'position':full['position']},.4,.04,g,op)['signal'];n=optical_readout({**base,'normal':full['normal']},.4,.04,g,op)['signal']
        close([base['signal'][i],full['signal'][i],p[i]-base['signal'][i],n[i]-base['signal'][i],full['signal'][i]-p[i]-n[i]+base['signal'][i]],
              [float(row[k]) for k in ['baseline_signal','full_signal','position_contribution','normal_contribution','nonlinear_interaction']])
    specs={s['id']:s for s in load('frozen_design.json')['confirmation_specs']}
    for row in csv_read(RES/'fixed_beam_drift.csv'):
        spec=specs[row['condition']];sol=restore(RES/'states'/f"{spec['id']}.npz",cache);g=sol.plate.g;op=Optics(**spec['optics'])
        if row['method']=='independent_plate':
            a=sol.optical_signal(x=spec['x'],y=spec['y'],optics=op);b=sol.optical_signal(x=spec['x'],y=spec['y'],optics=op,ray_mode='material_tracking')
        else:
            kw=model_kw({**spec},row['method']);a=force_forward(sol.loads['fn'],sol.loads['ft'],**kw);kw['ray_mode']='material_tracking';b=force_forward(sol.loads['fn'],sol.loads['ft'],**kw)
        close([*(a['spot_drift']*g.length),*(a['signal']-b['signal'])],[float(row[k]) for k in ['dx_m','dy_m','fixed_minus_material_vertical','fixed_minus_material_lateral']])


def scan_inverse_checks(scan,workers):
    """Re-invert stratified raw public observations in every nonlinear method;
    recompute both linear controls for ALL trajectory samples."""
    jobs=load('scan_jobs.json');chosen=[j for j in jobs if int(j['id'].split('_')[-1])%7==0]
    lookup={(r['id'],r['method']):r for r in scan}
    for fresh in jobs_run(chosen,workers):
        old=lookup[fresh['id'],fresh['method']];assert fresh['status']==old['status']
        if fresh['FN_N'] is not None:close([fresh['FN_N'],fresh['FT_N'],fresh['mu']],[old['FN_N'],old['FT_N'],old['mu']],atol=2e-13)
    cfg=load('synthetic_scan_interface/synthetic_instrument.json');g=Geometry(**cfg['geometry']);op=Optics(**cfg['optics'])
    zero=force_forward(0,0,g=g,optics=op,x=.35,y=.035,sensitivity=True);J=zero['force_jacobian'][:,[0,2]]
    for row in csv_read(RES/'synthetic_scan_interface/synthetic_quasi_static_voltages.csv'):
        signal=np.array(cfg['normalized_signal_per_volt'])@(np.array([float(row['V_vert']),float(row['V_lat'])])-cfg['voltage_offset_V'])-zero['signal']
        for m in ['diagonal','constant_J']:
            f=signal/np.diag(J) if m=='diagonal' else np.linalg.solve(J,signal)
            old=lookup[row['id'],m];close(f,[old['FN_N'],old['FT_N']],atol=1e-20)
    print(f'Scan re-inversion: {len(chosen)} stratified nonlinear fits and 252 raw-voltage linear controls.',flush=True)
    return len(chosen)


def fixed_noise_checks(workers):
    rows=load('noise_control_results.json');jobs=load('noise_control_jobs.json');truth=load('noise_control_truth.json');protocol=load('noise_control_protocol.json')
    rng=np.random.default_rng(20261130)
    for ci in [0,1,8,9]:
        subset=[r for r in truth if r['id'].startswith(f'fixed_noise_{ci}_')]
        assert len(subset)==7
        baseline=next(j['measurement'] for j in jobs if j['id']==f'fixed_noise_{ci}_-1')
        for row in subset:
            noise=np.zeros(2) if row['repeat']==-1 else rng.normal(0,1e-5,2)
            np.testing.assert_array_equal(noise,row['noise'])
            observation=next(j['measurement'] for j in jobs if j['id']==row['id'])
            close(observation['signal'],np.array(row['clean_signal'])+noise,atol=1e-16)
            assert {k:v for k,v in observation.items() if k!='signal'}=={k:v for k,v in baseline.items() if k!='signal'}
            assert not any(k in observation for k in ['N','mu','fn','ft','true_mu'])
    delta=np.random.default_rng(20261125).uniform(-1,1,(24,5))[0]*[5e-6,3e-6,.05,.1,1.]
    close(delta,protocol['fixed_delta'],atol=1e-20)
    lookup={(r['id'],r['method']):r for r in rows}
    for fresh in jobs_run(jobs,workers):
        old=lookup[fresh['id'],fresh['method']];assert fresh['status']==old['status']
        if fresh['FN_N'] is not None:close([fresh['FN_N'],fresh['FT_N'],fresh['mu']],[old['FN_N'],old['FT_N'],old['mu']],atol=2e-13)
    assert len(rows)==len(jobs)==84
    for p,v in load('noise_control_metrics.json').items():
        for m in METHODS:assert metrics([r for r in rows if r['protocol']==p and r['method']==m])==v[m]
    print('Fixed mismatch/noise isolation, seed stream, all 84 fits and metrics verified.',flush=True)
    return len(rows)
