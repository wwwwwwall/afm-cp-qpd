"""Fourth-stage numerical studies. Default light mode; --full is explicit.

All observations are SYNTHETIC / QUASI-STATIC. Source and split ledgers are
written before new nonlinear confirmation states; no test truth calibrates an
inverse. Modules can resume from saved equilibrium states, never cache timings.
"""
import os
for _key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[_key]='1'
from pathlib import Path
from dataclasses import replace
import argparse,copy,json,time
import numpy as np
from cpqpd.cp_qpd import Geometry,Optics,force_forward,forward,optical_readout
from cpqpd.cantilever import wedge_loads,torsion_decay
from cpqpd.refined import Refinement,RefinedSurface
from cpqpd.compressed import compress_linear
from cpqpd.plate_benchmark import PlateBenchmark,PlateSolution
from stage4_support import (ROOT,RES,METHODS,sha,write_json,csv_write,model_kw,config_ref,jobs_run,metrics,
    join_truth,save_state,restore,confirmation_specs,public_measurement,runtime_info)


def prepare():
    RES.mkdir(exist_ok=True,parents=True)
    if not (RES/'compression_selection.json').exists():
        selected={label:compress_linear(ROOT/f'results/stage3/linear_compliance_{label}.npz',RES/f'compact_{label}.json') for label in ['thin','standard']}
        write_json(RES/'compression_selection.json',selected)
    freeze=RES/'frozen_design.json'
    hashes={str(p.relative_to(ROOT)):sha(p) for p in [*sorted((ROOT/'docs/stage4_contract').glob('*')),RES/'compact_thin.json',RES/'compact_standard.json']}
    if freeze.exists():
        old=json.loads(freeze.read_text());assert old['frozen_sha256']==hashes,'Frozen calibration/contract changed; create a new confirmation split before continuing'
    else:
        write_json(freeze,dict(frozen_sha256=hashes,rule='linear-only Chebyshev selection v1',
            confirmation_seed=20261124,confirmation_specs=confirmation_specs(),created_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
            historical='previous8+4+3 are development only',independence='mechanical implementation separate, isotropic FvK and optical code shared'))
    write_json(RES/'runtime.json',runtime_info())
    print('Calibration and contract frozen; no new nonlinear truth used for modal selection.',flush=True)


def contribution_audit():
    rows=[]
    for label,h in [('thin',.3e-6),('standard',1e-6)]:
        g=replace(Geometry(),thickness=h);op=Optics()
        for method in METHODS:
            ref=config_ref(method,g)
            fixed=forward(np.zeros(4),g=g,optics=op,y=.04,boundary_mode='cantilever_refined',ray_mode='space_fixed',refinement=ref,sensitivity=True)
            material=forward(np.zeros(4),g=g,optics=op,y=.04,boundary_mode='cantilever_refined',ray_mode='material_tracking',refinement=ref,sensitivity=True)
            pos_only={**fixed,'dnormal':np.zeros_like(fixed['dnormal'])}
            normal_only={**fixed,'dposition':np.zeros_like(fixed['dposition'])}
            p=optical_readout(pos_only,.4,.04,g,op)['jacobian'];n=optical_readout(normal_only,.4,.04,g,op)['jacobian']
            np.testing.assert_allclose(fixed['jacobian'],p+n,atol=1e-12)
            for axis in range(2):
                for j in range(4):rows.append(dict(geometry=label,method=method,channel=axis,load_basis=j,
                    total=fixed['jacobian'][axis,j],position=p[axis,j],normal=n[axis,j],
                    fixed_minus_material=fixed['jacobian'][axis,j]-material['jacobian'][axis,j]))
    csv_write(RES/'zero_load_signal_contributions.csv',rows)


def historical(workers):
    import csv
    truth=[];jobs=[];cache={}
    groups=[('original',list(csv.DictReader((ROOT/'results/stage2/independent_blind_wedge.csv').open()))),
            ('heldout',list(csv.DictReader((ROOT/'results/stage3/changed_wedge_heldout.csv').open()))),
            ('finite',list(csv.DictReader((ROOT/'results/stage3/finite_optics_independent_blind.csv').open())))]
    for group,rr in groups:
        for i,r in enumerate(rr):
            path=ROOT/(f'results/stage2/blind_case_{i:02d}.npz' if group=='original' else f'results/stage3/heldout_{i:02d}.npz' if group=='heldout' else f'results/stage3/finite_optics_blind_{i:02d}.npz')
            sol=restore(path,cache);ident=f'historical_{group}_{i:02d}'
            op=Optics() if group!='finite' else Optics(**json.loads((ROOT/'results/stage3/summary.json').read_text())['finite_optics']['optics'])
            spec=dict(id=ident,geometry=sol.plate.g.__dict__,optics=op.__dict__,angle=float(r.get('wedge_angle_deg') or 0),
                      direction=int(r.get('scan_direction') or r.get('direction') or 1),preload=sol.loads['thermal_preload'],x=.4,y=.04,tip_height=1e-5)
            # Finite historical cases were force inversions; evaluate here under
            # their equivalent wedge contact law on a flat surface.
            if group=='finite':spec['angle']=0.;spec['direction']=-1
            clean=sol.optical_signal(optics=op)['signal'];noise=np.array([float(r['noise_vertical']),float(r['noise_lateral'])])
            mu=float(r.get('true_mu') or .25)
            truth.append(dict(id=ident,fn=sol.loads['fn'],ft=sol.loads['ft'],mu=mu,source=str(path.relative_to(ROOT)),source_sha256=sha(path)))
            for method in METHODS:jobs.append(dict(id=ident,method=method,measurement=public_measurement(spec,clean+noise),protocol='historical_development'))
    result=join_truth(jobs_run(jobs,workers),truth,jobs)
    write_json(RES/'historical_truth.json',truth);write_json(RES/'historical_jobs.json',jobs);write_json(RES/'historical_results.json',result)
    write_json(RES/'historical_metrics.json',{method:metrics([r for r in result if r['method']==method]) for method in METHODS})
    print('Historical regression completed (15 development conditions).',flush=True)


def validity(sol,state):
    from scipy.sparse import diags
    from scipy.sparse.linalg import eigsh
    p=sol.plate;d=sol.coefficients;o=p.ops
    slopes=np.hypot(o['wx']@d,o['wy']@d)
    ex=o['ux']@d+.5*(o['wx']@d)**2;ey=o['vy']@d+.5*(o['wy']@d)**2
    shear=o['uy']@d+o['vx']@d+(o['wx']@d)*(o['wy']@d)
    ext=p.load_vector(sol.loads['fn'],0,sol.loads['ft'],sol.loads['tip_height'],sol.loads['thermal_preload'])
    _,grad,h=p.energy_gradient_hessian(d,ext,True);scale=diags(p.preconditioner)
    lam=float(eigsh(scale@h@scale,k=1,which='SA',return_eigenvectors=False,tol=1e-7,maxiter=100000)[0])
    slope=float(np.max(slopes));strain=float(max(np.max(abs(ex)),np.max(abs(ey)),np.max(abs(shear))))
    return dict(max_slope=slope,max_membrane_strain=strain,scaled_Hessian_min_eigenvalue=lam,
                equilibrium_residual=float(np.linalg.norm(grad*p.preconditioner)/max(np.linalg.norm(ext*p.preconditioner),1e-12)),
                conservative_FvK_usable=bool(slope<=.3 and strain<=.01),stable_discrete=lam>0,
                optical_unsaturated=not state['saturation_warning'],captured_power=state['captured_power_fraction'])


def confirmation(workers):
    frozen=json.loads((RES/'frozen_design.json').read_text());specs=frozen['confirmation_specs'];truth=[];jobs=[];cache={}
    rng=np.random.default_rng(20261129)
    for i,spec in enumerate(specs):
        path=RES/'states'/f"{spec['id']}.npz";g=Geometry(**spec['geometry']);op=Optics(**spec['optics'])
        if path.exists():sol=restore(path,cache)
        else:
            key=(g.thickness,24,8)
            if key not in cache:cache[key]=PlateBenchmark(g,24,8)
            forces=wedge_loads(spec['N'],spec['mu'],spec['angle'],spec['direction'])
            sol=cache[key].solve(forces['fn'],ft=forces['ft'],thermal_preload=spec['preload']);save_state(path,sol)
        clean=sol.optical_signal(x=spec['x'],y=spec['y'],optics=op);noise=rng.normal(0,1e-5,2)
        diag=validity(sol,clean)
        truth.append(dict(id=spec['id'],fn=sol.loads['fn'],ft=sol.loads['ft'],mu=spec['mu'],N=spec['N'],
                          source=str(path.relative_to(ROOT)),source_sha256=sha(path),clean_signal=clean['signal'].tolist(),noise=noise.tolist(),**diag))
        for protocol,signal in [('confirmation_noiseless',clean['signal']),('confirmation_white_noise',clean['signal']+noise)]:
            for method in METHODS:
                jobs.append(dict(id=spec['id']+'_'+protocol,condition_id=spec['id'],method=method,measurement=public_measurement(spec,signal),protocol=protocol))
        print(f'Independent confirmation {i+1}/16 equilibrium and stability checked.',flush=True)
    expanded=[dict(t,id=t['id']+'_'+protocol) for t in truth for protocol in ['confirmation_noiseless','confirmation_white_noise']]
    result=join_truth(jobs_run(jobs,workers),expanded,jobs)
    write_json(RES/'confirmation_truth.json',truth);write_json(RES/'confirmation_jobs.json',jobs);write_json(RES/'confirmation_results.json',result)
    summary={protocol:{m:metrics([r for r in result if r['method']==m and r['protocol']==protocol]) for m in METHODS} for protocol in ['confirmation_noiseless','confirmation_white_noise']}
    for protocol,m in summary.items():
        grid=m['calibrated_refined'];compact=m['low_rank_calibrated']
        summary[protocol]['compression_gate']={axis:compact[axis+'_RMSE']<=grid[axis+'_RMSE']+max(.2*grid[axis+'_RMSE'],.05e-9) for axis in ['FN','FT']}
    # Paired physical-condition bootstrap, not technical replicates.
    ci={};rng=np.random.default_rng(20261128)
    for protocol in summary:
        ci[protocol]={}
        for axis in ['FN','FT']:
            errors={m:np.array([r[axis+'_N']-r['true_'+axis+'_N'] for r in result if r['method']==m and r['protocol']==protocol]) for m in METHODS}
            idx=rng.integers(0,16,(2000,16));draws={m:np.sqrt(np.mean(e[idx]**2,axis=1)) for m,e in errors.items()}
            ci[protocol][axis]={m:np.percentile(d,[2.5,97.5]).tolist() for m,d in draws.items()}
            ci[protocol][axis]['compact_minus_grid_RMSE']=np.percentile(draws['low_rank_calibrated']-draws['calibrated_refined'],[2.5,97.5]).tolist()
    write_json(RES/'confirmation_metrics.json',summary);write_json(RES/'confirmation_bootstrap.json',ci)
    print('Frozen confirmation evaluated; no modal/parameter retuning follows.',flush=True)


def perturb_observation(obs,values):
    out=copy.deepcopy(obs);g=Geometry(**out['geometry'])
    dx,dy,dh,dH,dbeta=values
    out['x']+=dx/g.length;out['y']+=dy/g.length
    out['geometry']['thickness']*=1+dh;out['tip_height']*=1+dH;out['optics']['roll_deg']+=dbeta
    out['compliance_policy']='frozen_reference'
    return out


def robustness(workers):
    specs=json.loads((RES/'frozen_design.json').read_text())['confirmation_specs']
    truth0=json.loads((RES/'confirmation_truth.json').read_text());selected=[0,1,8,9];truth=[];jobs=[]
    limits=np.array([5e-6,3e-6,.05,.1,1.]);names=['laser_x','laser_y','thickness','tip_height','detector_roll']
    # Same truth under all inverse mismatches. Noise-free before noise repeats.
    for ci in selected:
        spec=specs[ci];t=truth0[ci];base=public_measurement(spec,t['clean_signal'])
        for axis in range(5):
            for level in [-1.,-.5,0.,.5,1.]:
                delta=np.zeros(5);delta[axis]=level*limits[axis];ident=f'factor_{ci}_{axis}_{level}'
                truth.append(dict(t,id=ident))
                for m in METHODS:jobs.append(dict(id=ident,condition_id=t['id'],method=m,measurement=perturb_observation(base,delta),protocol='one_factor_noiseless',factor=names[axis],level=level))
    rng=np.random.default_rng(20261125);joint=rng.uniform(-1,1,(24,5))*limits
    for j,delta in enumerate(joint):
        for ci in [0,8]:
            t=truth0[ci];base=public_measurement(specs[ci],t['clean_signal']);ident=f'joint_{j}_{ci}'
            truth.append(dict(t,id=ident))
            for m in METHODS:jobs.append(dict(id=ident,condition_id=t['id'],method=m,measurement=perturb_observation(base,delta),protocol='joint_noiseless',repeat=j))
    noiseless=join_truth(jobs_run(jobs,workers),truth,jobs)
    print('Robustness noiseless sweeps completed; independent technical noise follows.',flush=True)
    rng=np.random.default_rng(20261126);noise_jobs=[];noise_truth=[]
    for rep in range(6):
        delta=rng.uniform(-1,1,5)*limits
        for ci in selected:
            t=truth0[ci];base=public_measurement(specs[ci],np.array(t['clean_signal'])+rng.normal(0,1e-5,2));ident=f'noise_{rep}_{ci}'
            noise_truth.append(dict(t,id=ident))
            for m in METHODS:noise_jobs.append(dict(id=ident,condition_id=t['id'],method=m,measurement=perturb_observation(base,delta),protocol='joint_with_white_technical_repeat',repeat=rep))
    # Explicit failure probes; not part of the bounded tolerance distribution.
    for label,change in [('ray_outside',dict(x=.6)),('detector_saturated',dict(signal=[.9999,.01])),('dark_large_signal',dict(signal=[2.,2.]))]:
        t=truth0[8];obs=public_measurement(specs[8],t['clean_signal']);obs.update(change);ident='stress_'+label
        noise_truth.append(dict(t,id=ident))
        for m in METHODS:noise_jobs.append(dict(id=ident,condition_id=t['id'],method=m,measurement=obs,protocol='failure_stress'))
    noisy=join_truth(jobs_run(noise_jobs,workers),noise_truth,noise_jobs)
    jobs+=noise_jobs;truth+=noise_truth;result=noiseless+noisy
    write_json(RES/'robustness_truth.json',truth);write_json(RES/'robustness_jobs.json',jobs);write_json(RES/'robustness_results.json',result)
    grouped={protocol:{m:metrics([r for r in result if r['protocol']==protocol and r['method']==m]) for m in METHODS} for protocol in sorted(set(r['protocol'] for r in result))}
    write_json(RES/'robustness_metrics.json',grouped)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--full',action='store_true');p.add_argument('--workers',type=int,default=2)
    p.add_argument('--module',choices=['all','prepare','historical','confirmation','boundary','robustness','noise_control','timing','scan','report'],default='all')
    args=p.parse_args();prepare()
    if args.module=='prepare':return
    if args.module in ['all','historical']:
        contribution_audit();historical(args.workers)
    if not args.full:
        print('Light run complete. Use --full for new nonlinear studies.',flush=True);return
    if args.module in ['all','confirmation']:confirmation(args.workers)
    if args.module in ['all','boundary']:
        from stage4_fields import boundary
        boundary()
    if args.module in ['all','robustness']:robustness(args.workers)
    if args.module in ['all','noise_control']:
        from stage4_noise_control import noise_control
        noise_control(args.workers)
    if args.module in ['all','timing']:
        from stage4_efficiency import benchmark
        benchmark()
    if args.module in ['all','scan']:
        from stage4_scan import scan
        scan(args.workers)
    if args.module in ['all','report']:
        from stage4_postprocess import derive
        derive()
        from stage4_report import write_reports
        write_reports()


if __name__=='__main__':main()
