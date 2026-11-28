"""Refinement ablation, zero-load calibration, held-out inversion and optics.

Calibration writes only linear zero-preload states. All nonlinear observations
are generated separately on a finer independent plate and never fit here.
"""
from pathlib import Path
from dataclasses import replace
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from cpqpd.cp_qpd import Geometry, Optics, forward, force_forward, cantilever_loads, quadrant_response
from cpqpd.cantilever import (constrained_inverse, root_layer_balance_residual, torsion_decay,
                            cantilever_curvature, gamma_b, wedge_loads, CPTransport)
from cpqpd.refined import RefinedSurface, Refinement, calibrate_compliance, root_profile
from cpqpd.plate_benchmark import PlateBenchmark, PlateSolution

ROOT=Path(__file__).resolve().parent
RES=ROOT/'results/stage3'; FIG=ROOT/'figures'
G=replace(Geometry(),thickness=.3e-6)
O=Optics(); COLORS=['#2463A5','#1C987C','#D47726','#7957A3','#B94862']


def table(name, rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (RES/name).open('w',newline='') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)


def save(fig,name):
    for ext in ['png','svg']:fig.savefig(FIG/(name+'.'+ext),dpi=190)
    plt.close(fig)


def restore(path,cache):
    data=np.load(path);loads=json.loads(str(data['loads_json']));geom=Geometry(**json.loads(str(data['geometry_json'])))
    key=(geom.thickness,loads['nx'],loads['ny'])
    if key not in cache:cache[key]=PlateBenchmark(geom,loads['nx'],loads['ny'])
    return PlateSolution(cache[key],data['coefficients'],json.loads(str(data['log_json'])),loads)


def ablation_and_inverse(calibration):
    print('Stage 3: transverse ablation and independent nonlinear blind forces...',flush=True)
    configs={
        'CP_baseline':None,
        'geometric_only':Refinement(anticlastic=False,inplane_bending=False,root_layer='exponential',shear_torsion_coupling=False),
        'anticlastic_side':Refinement(shear_torsion_coupling=False),
        'mechanical_refined':Refinement(),
        'calibrated_refined':Refinement(compliance=str(calibration))}
    old=list(csv.DictReader((ROOT/'results/stage2/independent_blind_wedge.csv').open()))
    rng=np.random.default_rng(20261112);noise=rng.normal(0,1e-5,(len(old),2))
    cache={};rows=[]
    for i,observation in enumerate(old):
        sol=restore(ROOT/f'results/stage2/blind_case_{i:02d}.npz',cache)
        assert sol.loads['moment_convention']=='cross_product'
        truth=sol.optical_signal()['signal']
        signal=truth+noise[i]
        fn,ft=sol.loads['fn'],sol.loads['ft']
        direction=int(observation['scan_direction'])
        for name,cfg in configs.items():
            mode='cantilever_cp' if cfg is None else 'cantilever_refined'
            pred=force_forward(fn,ft,g=G,thermal_preload=1e-7,boundary_mode=mode,refinement=cfg)
            fit=constrained_inverse(signal,G,O,thermal_preload=1e-7,boundary_mode=mode,refinement=cfg,
                                     constraint='wedge',wedge_angle_deg=15,direction=direction,initial=(.7,.25))
            rows.append(dict(case=i,model=name,N_N=float(observation['normal_reaction_N']),direction=direction,
                             true_FN_N=fn,true_FT_N=ft,true_mu=.25,
                             plate_vertical=truth[0],plate_lateral=truth[1],noise_vertical=noise[i,0],noise_lateral=noise[i,1],
                             vertical_discrepancy=pred['signal'][0]-truth[0],lateral_discrepancy=pred['signal'][1]-truth[1],
                             recovered_FN_N=fit['fn'],recovered_FT_N=fit['ft'],recovered_mu=fit['parameters'][1],
                             success=fit['success'],at_bounds=fit['at_bounds'],condition=fit['condition']))
        print(f'  blind case {i+1}/8 evaluated in all five ablations',flush=True)
    table('ablation_blind_inverse.csv',rows)
    metrics={}
    for name in configs:
        rr=[r for r in rows if r['model']==name]
        metrics[name]=dict(FN_RMSE_N=float(np.sqrt(np.mean([(r['recovered_FN_N']-r['true_FN_N'])**2 for r in rr]))),
                          FT_RMSE_N=float(np.sqrt(np.mean([(r['recovered_FT_N']-r['true_FT_N'])**2 for r in rr]))),
                          max_mu_error=float(max(abs(r['recovered_mu']-.25) for r in rr)),
                          mu_range=[min(r['recovered_mu'] for r in rr),max(r['recovered_mu'] for r in rr)],
                          all_successful=all(r['success'] and not r['at_bounds'] for r in rr))
    fig,ax=plt.subplots(2,2,figsize=(12,8))
    labels=['Baseline','Geom. normal','Anti.+side','+moment coupling','+linear compliance']
    for a,key,title in [(ax[0,0],'FN_RMSE_N','(a) Normal-force error'),(ax[0,1],'FT_RMSE_N','(b) Lateral-force error')]:
        a.bar(range(5),[metrics[n][key]*1e9 for n in configs],color=COLORS)
        a.set_xticks(range(5),labels,rotation=25,ha='right',fontsize=8);a.set(ylabel='Independent-data RMSE (nN)',title=title)
    for color,name in zip(COLORS,configs):
        rr=[r for r in rows if r['model']==name]
        ax[1,0].plot(range(1,9),[r['recovered_mu'] for r in rr],'o-',ms=3,color=color,label=name)
        ax[1,1].plot(range(1,9),[r['lateral_discrepancy'] for r in rr],'o-',ms=3,color=color,label=name)
    ax[1,0].axhspan(.24,.26,color='gray',alpha=.15);ax[1,0].axhline(.25,color='black',ls='--',lw=1)
    ax[1,0].set(xlabel='Independent blind case',ylabel='Recovered friction coefficient',title='(c) No blind-data coefficient fitting')
    ax[1,1].set(xlabel='Independent blind case',ylabel='Lateral signal discrepancy',title='(d) Mechanical contributions separated')
    ax[1,1].legend(frameon=False,fontsize=7)
    save(fig,'09_transverse_refinement_and_blind_ablation')
    return metrics,cache


def heldout_cases(calibration,cache):
    print('Stage 3: changed wedge/friction held-out cases...',flush=True)
    plate=cache[(G.thickness,24,8)]
    cfg=Refinement(compliance=str(calibration));rng=np.random.default_rng(20261113)
    rows=[]
    for i,(normal,mu,theta,sign) in enumerate([(5e-8,.2,10,-1),(9e-8,.2,10,1),(5e-8,.3,20,1),(9e-8,.3,20,-1)]):
        forces=wedge_loads(normal,mu,theta,sign)
        sol=plate.solve(forces['fn'],ft=forces['ft'],thermal_preload=1e-7)
        np.savez_compressed(RES/f'heldout_{i:02d}.npz',coefficients=sol.coefficients,
                            geometry_json=json.dumps(G.__dict__),loads_json=json.dumps(sol.loads),log_json=json.dumps(sol.log))
        clean=sol.optical_signal()['signal'];noise=rng.normal(0,1e-5,2)
        fit=constrained_inverse(clean+noise,G,O,thermal_preload=1e-7,constraint='wedge',
                                 wedge_angle_deg=theta,direction=sign,boundary_mode='cantilever_refined',
                                 refinement=cfg,initial=(.7,.25))
        rows.append(dict(case=i,true_FN_N=forces['fn'],true_FT_N=forces['ft'],true_mu=mu,wedge_angle_deg=theta,direction=sign,
                         recovered_FN_N=fit['fn'],recovered_FT_N=fit['ft'],recovered_mu=fit['parameters'][1],
                         noise_vertical=noise[0],noise_lateral=noise[1],plate_vertical=clean[0],plate_lateral=clean[1],
                         equilibrium_residual=sol.log[-1]['relative_residual'],success=fit['success'],at_bounds=fit['at_bounds']))
        print(f'  changed-condition held-out case {i+1}/4 solved',flush=True)
    table('changed_wedge_heldout.csv',rows)
    return dict(number_of_cases=4,noise_seed=20261113,
                FT_RMSE_N=float(np.sqrt(np.mean([(r['recovered_FT_N']-r['true_FT_N'])**2 for r in rows]))),
                FN_RMSE_N=float(np.sqrt(np.mean([(r['recovered_FN_N']-r['true_FN_N'])**2 for r in rows]))),
                max_mu_error=max(abs(r['recovered_mu']-r['true_mu']) for r in rows),
                all_successful=all(r['success'] and not r['at_bounds'] for r in rows))


def root_audit():
    mapped=cantilever_loads(1e-7,0,3e-8,10e-6,G,1e-7);z=mapped['z'];lam=torsion_decay(G)
    rows=[];xs=np.unique(np.r_[np.linspace(-.5,-.25,200),np.linspace(-.25,.5,100)])
    surfaces={kind:RefinedSurface(z,G,Refinement(root_layer=kind,shear_torsion_coupling=False)) for kind in ['exponential','smooth']}
    old=CPTransport(z,G)
    for x in xs:
        c=cantilever_curvature(x,*z[:3]).real;s=x+.5;ex=np.exp(-lam*s);strainf=1-(1+lam*s)*ex
        for kind in surfaces:
            f,fp,fpp,fppp,integ=root_profile(s,lam,kind)
            r=gamma_b(G)*(z[0]*(strainf-1)*c+(z[3]*fppp+z[0]*strainf*z[3]*fp)*.08)
            state=surfaces[kind].evaluate(x,.08);reference=old.evaluate(x,.08);reverse=old.evaluate(x,.08,path='vu')
            rows.append(dict(x=x,region='laser' if .1<=x<=.45 else 'outside_laser',profile=kind,
                             twist_fraction=f,third_derivative=fppp,root_balance_proxy=r,
                             normal_x=state['normal'][0],normal_y=state['normal'][1],
                             inherited_CP_path_angle=np.arctan2(np.linalg.norm(np.cross(reference['normal'],reverse['normal'])),reference['normal']@reverse['normal'])))
    table('root_global_and_laser_region.csv',rows)
    metrics={}
    for kind in surfaces:
        rr=[r for r in rows if r['profile']==kind]
        metrics[kind]=dict(global_max_abs_proxy=max(abs(r['root_balance_proxy']) for r in rr),
                           laser_region_max_abs_proxy=max(abs(r['root_balance_proxy']) for r in rr if r['region']=='laser'),
                           root_third_derivative=root_profile(0,lam,kind)[3],
                           boundary_partition_end_s=2/lam)
    ss=surfaces['smooth'].evaluate(.4,.04);ee=surfaces['exponential'].evaluate(.4,.04)
    metrics['laser_normal_difference_rad']=float(np.arctan2(np.linalg.norm(np.cross(ss['normal'],ee['normal'])),ss['normal']@ee['normal']))
    fig,ax=plt.subplots(1,3,figsize=(13,4.2))
    for color,kind in zip(COLORS,surfaces):
        rr=[r for r in rows if r['profile']==kind]
        ax[0].plot(np.array([r['x'] for r in rr])+.5,[r['twist_fraction'] for r in rr],color=color,label=kind)
        ax[1].semilogy(np.array([r['x'] for r in rr])+.5,np.maximum([abs(r['root_balance_proxy']) for r in rr],1e-20),color=color,label=kind)
        ax[2].plot([r['x'] for r in rr],[r['normal_y'] for r in rr],color=color,label=kind)
    ax[0].set(xlim=(0,.25),xlabel='s/L from clamp',ylabel='Twist-rate fraction',title='(a) Root derivatives flattened')
    ax[1].axvspan(.6,.95,color='gray',alpha=.15)
    ax[1].set(xlabel='s/L from clamp',ylabel='Absolute root balance proxy',title='(b) Peak is relocated, not eliminated')
    ax[2].set(xlim=(.1,.45),xlabel='Laser coordinate x',ylabel='Geometric normal nY',title='(c) Compare the actual laser region')
    ax[0].legend(frameon=False);save(fig,'10_root_layer_global_vs_laser_region')
    return metrics


def finite_optics(calibration):
    print('Stage 3: finite-aperture dead-gap optical closure and envelope...',flush=True)
    op=Optics(waist=.0005,distance=.03,aperture_half_width=.0015,quadrant_gap=30e-6,roll_deg=3.)
    rows=[]
    for centroid in np.linspace(-.002,.002,151):
        s=quadrant_response([centroid,.0001],op)
        ideal=quadrant_response([centroid,.0001],replace(op,aperture_half_width=None,quadrant_gap=0))
        rows.append(dict(centroid_m=centroid,finite_signal=s['signal'][0],ideal_signal=ideal['signal'][0],
                         derivative_per_m=s['centroid_derivative'][0],captured_power=s['captured_power_fraction']))
    table('finite_qpd_response.csv',rows)
    cfg=Refinement(compliance=str(calibration));force_rows=[]
    for fn in np.linspace(0,1.2e-6,81):
        s=force_forward(fn,.3*fn,g=Geometry(),optics=op,boundary_mode='cantilever_refined',refinement=cfg,sensitivity=True)
        sv=np.linalg.svd(s['force_jacobian'][:,[0,2]]*1e-7,compute_uv=False)
        force_rows.append(dict(FN_N=fn,vertical=s['signal'][0],lateral=s['signal'][1],
                               captured_power=s['captured_power_fraction'],saturation=s['saturation_warning'],
                               singular_max=sv[0],singular_min=sv[-1],condition=sv[0]/sv[-1]))
    table('finite_small_spot_sensitivity_envelope.csv',force_rows)
    plate=PlateBenchmark(Geometry(),24,8);blind=[];rng=np.random.default_rng(20261112)
    for i,fn in enumerate([5e-8,1e-7,1.5e-7]):
        ft=.25*fn;sol=plate.solve(fn,ft=ft)
        np.savez_compressed(RES/f'finite_optics_blind_{i:02d}.npz',coefficients=sol.coefficients,
                            geometry_json=json.dumps(Geometry().__dict__),loads_json=json.dumps(sol.loads),log_json=json.dumps(sol.log))
        s=sol.optical_signal(optics=op);noise=rng.normal(0,1e-5,2)
        fit=constrained_inverse(s['signal']+noise,Geometry(),op,refinement=cfg,boundary_mode='cantilever_refined',initial=(1.,.2))
        blind.append(dict(case=i,true_FN_N=fn,true_FT_N=ft,recovered_FN_N=fit['fn'],recovered_FT_N=fit['ft'],
                          plate_vertical=s['signal'][0],plate_lateral=s['signal'][1],noise_vertical=noise[0],noise_lateral=noise[1],
                          captured_power=s['captured_power_fraction'],success=fit['success'],saturated=s['saturation_warning']))
    table('finite_optics_independent_blind.csv',blind)
    fig,ax=plt.subplots(2,2,figsize=(12,8))
    ax[0,0].plot([r['centroid_m']*1e3 for r in rows],[r['finite_signal'] for r in rows],label='Finite + gap',color=COLORS[0])
    ax[0,0].plot([r['centroid_m']*1e3 for r in rows],[r['ideal_signal'] for r in rows],'--',label='Infinite, no gap',color=COLORS[2])
    ax[0,0].set(xlabel='Detector centroid (mm)',ylabel='Normalized difference/sum',title='(a) Actual integrated quadrant currents');ax[0,0].legend(frameon=False)
    ax[0,1].plot([r['centroid_m']*1e3 for r in rows],[r['captured_power'] for r in rows],color=COLORS[1])
    ax[0,1].set(xlabel='Detector centroid (mm)',ylabel='Captured incident-power fraction',title='(b) Gap and clipping reduce the sum current')
    ax[1,0].semilogy([r['FN_N']*1e9 for r in force_rows],np.maximum([r['singular_min'] for r in force_rows],1e-16),color=COLORS[0])
    onset=next(r['FN_N'] for r in force_rows if r['saturation'])
    ax[1,0].axvspan(onset*1e9,force_rows[-1]['FN_N']*1e9,color=COLORS[2],alpha=.12)
    ax[1,0].axvline(onset*1e9,color=COLORS[2],ls='--',lw=1)
    ax[1,0].set(xlabel='FN (nN), h = 1 um',ylabel='Smallest scaled sensitivity singular value',title='(c) Sensitivity is lost near saturation')
    ax[1,1].plot([r['true_FN_N']*1e9 for r in blind],[(r['recovered_FN_N']-r['true_FN_N'])*1e9 for r in blind],'o-',label='FN error')
    ax[1,1].plot([r['true_FN_N']*1e9 for r in blind],[(r['recovered_FT_N']-r['true_FT_N'])*1e9 for r in blind],'s-',label='FT error')
    ax[1,1].set(xlabel='Independent plate FN (nN)',ylabel='Recovered-force bias (nN)',title='(d) Small-spot cross-model optical loop');ax[1,1].legend(frameon=False)
    save(fig,'11_finite_aperture_gap_and_sensitivity_envelope')
    return dict(optics=op.__dict__,envelope_max_FN_N=force_rows[-1]['FN_N'],
                first_sampled_saturation_FN_N=onset,FN_RMSE_N=float(np.sqrt(np.mean([(r['recovered_FN_N']-r['true_FN_N'])**2 for r in blind]))),
                FT_RMSE_N=float(np.sqrt(np.mean([(r['recovered_FT_N']-r['true_FT_N'])**2 for r in blind]))),
                all_successful=all(r['success'] for r in blind),all_unsaturated=all(not r['saturated'] for r in blind))


def run_stage3():
    RES.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    print('Stage 3: zero-preload linear compliance calibration on 12x4 mesh...',flush=True)
    cal=RES/'linear_compliance_thin.npz';normal=RES/'linear_compliance_standard.npz'
    metadata=calibrate_compliance(cal,G);calibrate_compliance(normal,Geometry())
    metrics,cache=ablation_and_inverse(cal)
    held=heldout_cases(cal,cache);root=root_audit();optical=finite_optics(normal)
    final=metrics['calibrated_refined']
    summary=dict(status='numerical_model_refinement_not_hardware_validation',moment_convention='cross_product',
                 calibration=metadata,blind_ablation=metrics,changed_wedge_heldout=held,root_audit=root,finite_optics=optical,
                 targets=dict(FT_RMSE_below_1nN=final['FT_RMSE_N']<1e-9,mu_within_001=final['max_mu_error']<=.01),
                 elapsed_seconds=time.perf_counter()-start)
    (RES/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    from stage3_report import write_reports
    write_reports(summary)
    print('Stage 3 targets: '+json.dumps(summary['targets']),flush=True)
    return summary
