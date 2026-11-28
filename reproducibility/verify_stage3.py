"""Re-evaluate saved independent states and inverses, rather than trust summaries.

Run after pytest and run_demo. Calibration is checked against its four LINEAR
plate equations and zero-load shape derivatives; all nonlinear observations
are on a different mesh. This audit does not establish hardware accuracy.
"""
from pathlib import Path
from dataclasses import replace
import csv
import hashlib
import json
import re
import numpy as np
from cpqpd.cp_qpd import Geometry, Optics, force_forward, forward, quadrant_response, cantilever_loads
from cpqpd.cantilever import constrained_inverse, torsion_decay, gamma_b, cantilever_curvature, wedge_loads
from cpqpd.refined import Refinement, RefinedSurface, root_profile
from cpqpd.plate_benchmark import PlateBenchmark, PlateSolution
from verify_stage2 import verify as verify_stage2

ROOT=Path(__file__).resolve().parent
RES=ROOT/'results/stage3'


def read_csv(name):
    with (RES/name).open() as stream:return list(csv.DictReader(stream))


def close(a,b,atol=1e-13,rtol=1e-10):
    np.testing.assert_allclose(a,b,atol=atol,rtol=rtol)


def metrics(rows,mu=True):
    out={axis+'_RMSE_N':float(np.sqrt(np.mean([(float(r['recovered_'+axis+'_N'])-float(r['true_'+axis+'_N']))**2 for r in rows]))) for axis in ['FN','FT']}
    if mu:
        values=[float(r['recovered_mu']) for r in rows]
        out.update(max_mu_error=max(abs(float(r['recovered_mu'])-float(r['true_mu'])) for r in rows),mu_range=[min(values),max(values)])
    return out


def verify():
    stage2=verify_stage2()
    summary=json.loads((RES/'summary.json').read_text())
    combined=json.loads((ROOT/'results/summary.json').read_text())['stage3']
    assert combined==summary and summary['moment_convention']=='cross_product'
    cache={};states=[];inverse_checks=[];calibration_checks=[]

    def plate_for(g,nx,ny):
        key=(tuple(sorted(g.__dict__.items())),nx,ny)
        if key not in cache:cache[key]=PlateBenchmark(g,nx,ny)
        return cache[key]

    def restore(path,optics=Optics()):
        with np.load(path) as data:
            g=Geometry(**json.loads(str(data['geometry_json'])))
            loads=json.loads(str(data['loads_json']))
            assert loads['nonlinear'] and loads['moment_convention']=='cross_product'
            assert [loads['nx'],loads['ny']]==[24,8]
            plate=plate_for(g,24,8);d=data['coefficients']
            ext=plate.load_vector(loads['fn'],loads['fl'],loads['ft'],loads['tip_height'],loads['thermal_preload'])
            _,grad=plate.energy_gradient_hessian(d,ext)
            residual=float(np.linalg.norm(grad*plate.preconditioner)/max(np.linalg.norm(ext*plate.preconditioner),1e-12))
            assert residual<2e-9,(path,residual)
            sol=PlateSolution(plate,d,json.loads(str(data['log_json'])),loads)
        state=sol.optical_signal(optics=optics)
        assert state['intersection_residual']<1e-13
        states.append(dict(file=str(path.relative_to(ROOT)),equilibrium_residual=residual,
                           intersection_residual=state['intersection_residual']))
        return sol,state

    def observed(row,sol,state,noise):
        close([sol.loads['fn'],sol.loads['ft']],[float(row['true_FN_N']),float(row['true_FT_N'])],atol=1e-22)
        close(state['signal'],[float(row['plate_vertical']),float(row['plate_lateral'])])
        np.testing.assert_array_equal(noise,[float(row['noise_vertical']),float(row['noise_lateral'])])
        return state['signal']+noise

    def inverse(row,signal,g,op=Optics(),**kw):
        fit=constrained_inverse(signal,g,op,**kw)
        assert fit['success'] and not fit['at_bounds'] and not fit['saturation_warning']
        assert row['success']=='True'
        close([fit['fn'],fit['ft']],[float(row['recovered_FN_N']),float(row['recovered_FT_N'])],atol=2e-16,rtol=1e-8)
        if 'recovered_mu' in row:close(fit['parameters'][1],float(row['recovered_mu']),atol=2e-9)
        inverse_checks.append(dict(case=row['case'],model=row.get('model','heldout_or_finite'),condition=fit['condition'],residual_norm=fit['residual_norm']))

    # Independently check provenance, linear equations, parameter basis and
    # corrected zero-load derivatives at spline knots. No nonlinear states read.
    for filename in ['linear_compliance_thin.npz','linear_compliance_standard.npz']:
        with np.load(RES/filename) as data:
            meta=json.loads(str(data['metadata_json']));g=Geometry(**meta['geometry'])
            assert meta['calibration']=='zero_preload_linear_plate_only'
            assert meta['nonlinear_blind_data_used'] is False
            assert meta['mesh']==[12,4] and meta['force_amplitude_N']==1e-10
            plate=plate_for(g,*meta['mesh']);amp=meta['force_amplitude_N']
            forces=[(amp,0,0,0),(0,amp,0,0),(0,0,amp,0),(0,0,0,amp)]
            residuals=[];coeff=data['linear_plate_coefficients'];zs=data['calibration_z']
            for i,(fn,fl,ft,thermal) in enumerate(forces):
                ext=plate.load_vector(fn,fl,ft,meta['tip_height'],thermal)
                grad=plate.klinear@coeff[i]-ext
                residuals.append(float(np.linalg.norm(grad*plate.preconditioner)/np.linalg.norm(ext*plate.preconditioner)))
                assert residuals[-1]<1e-8
                close(zs[i],cantilever_loads(fn,fl,ft,meta['tip_height'],g,thermal)['z'],atol=1e-20)
            surface=RefinedSurface(np.zeros(4),g,Refinement(compliance=str(RES/filename)),sensitivity=True)
            shape_error=0.
            for ii in [0,10,36,72,80]:
                for jj in [0,8,16,24,32]:
                    x,y=data['x'][ii],data['y'][jj]
                    displacement=np.array([plate.evaluate(d,x,y)['position']/g.length-[x+.5,y,0] for d in coeff])
                    expected=np.linalg.solve(zs,displacement)*g.length
                    shape_error=max(shape_error,float(np.max(abs(surface.evaluate(x,y)['dposition'].T-expected))))
            assert shape_error<2e-14,(filename,shape_error)
            calibration_checks.append(dict(file=filename,mesh=meta['mesh'],zero_preload=True,linear_only=True,
                                          linear_residuals=residuals,max_zero_load_derivative_error_m=shape_error))
    print('Verified both linear calibrations, loads, mesh separation and zero-load derivatives.',flush=True)

    g=replace(Geometry(),thickness=.3e-6)
    cal=str(RES/'linear_compliance_thin.npz')
    configs=dict(CP_baseline=None,
                 geometric_only=Refinement(anticlastic=False,inplane_bending=False,root_layer='exponential',shear_torsion_coupling=False),
                 anticlastic_side=Refinement(shear_torsion_coupling=False),mechanical_refined=Refinement(),
                 calibrated_refined=Refinement(compliance=cal))
    rows=read_csv('ablation_blind_inverse.csv');assert len(rows)==40
    noise=np.random.default_rng(20261112).normal(0,1e-5,(8,2))
    for i in range(8):
        sol,state=restore(ROOT/f'results/stage2/blind_case_{i:02d}.npz')
        for name,cfg in configs.items():
            row=next(r for r in rows if int(r['case'])==i and r['model']==name)
            signal=observed(row,sol,state,noise[i])
            mode='cantilever_cp' if cfg is None else 'cantilever_refined'
            pred=force_forward(sol.loads['fn'],sol.loads['ft'],g=g,thermal_preload=1e-7,boundary_mode=mode,refinement=cfg)
            close(pred['signal']-state['signal'],[float(row['vertical_discrepancy']),float(row['lateral_discrepancy'])])
            inverse(row,signal,g,thermal_preload=1e-7,boundary_mode=mode,refinement=cfg,
                    constraint='wedge',wedge_angle_deg=15,direction=int(row['direction']),initial=(.7,.25))
        print(f'Recomputed blind case {i+1}/8 in all five ablations.',flush=True)
    recomputed={}
    for name in configs:
        subset=[r for r in rows if r['model']==name];m=metrics(subset);recomputed[name]=m
        for key,value in m.items():close(value,summary['blind_ablation'][name][key],atol=1e-20)
        assert summary['blind_ablation'][name]['all_successful']

    held=read_csv('changed_wedge_heldout.csv');assert len(held)==4
    rng=np.random.default_rng(20261113)
    for i,(normal,mu,theta,sign) in enumerate([(5e-8,.2,10,-1),(9e-8,.2,10,1),(5e-8,.3,20,1),(9e-8,.3,20,-1)]):
        row=held[i];sol,state=restore(RES/f'heldout_{i:02d}.npz');signal=observed(row,sol,state,rng.normal(0,1e-5,2))
        expected=wedge_loads(normal,mu,theta,sign)
        close([sol.loads['fn'],sol.loads['ft']],[expected['fn'],expected['ft']],atol=1e-22)
        inverse(row,signal,g,thermal_preload=1e-7,constraint='wedge',wedge_angle_deg=theta,direction=sign,
                boundary_mode='cantilever_refined',refinement=configs['calibrated_refined'],initial=(.7,.25))
    held_metrics=metrics(held)
    for key in ['FN_RMSE_N','FT_RMSE_N','max_mu_error']:close(held_metrics[key],summary['changed_wedge_heldout'][key],atol=1e-20)

    op=Optics(**summary['finite_optics']['optics']);standard=Refinement(compliance=str(RES/'linear_compliance_standard.npz'))
    finite=read_csv('finite_optics_independent_blind.csv');assert len(finite)==3
    rng=np.random.default_rng(20261112)
    for i,row in enumerate(finite):
        sol,state=restore(RES/f'finite_optics_blind_{i:02d}.npz',op)
        signal=observed(row,sol,state,rng.normal(0,1e-5,2))
        assert not state['saturation_warning'] and row['saturated']=='False'
        close(state['captured_power_fraction'],float(row['captured_power']))
        inverse(row,signal,Geometry(),op,refinement=standard,boundary_mode='cantilever_refined',initial=(1.,.2))
    finite_metrics=metrics(finite,mu=False)
    for key,val in finite_metrics.items():close(val,summary['finite_optics'][key],atol=1e-20)
    for row in read_csv('finite_qpd_response.csv'):
        out=quadrant_response([float(row['centroid_m']),.0001],op)
        close([out['signal'][0],out['captured_power_fraction'],out['centroid_derivative'][0]],
              [float(row['finite_signal']),float(row['captured_power']),float(row['derivative_per_m'])])
    for row in read_csv('finite_small_spot_sensitivity_envelope.csv'):
        fn=float(row['FN_N'])
        state=force_forward(fn,.3*fn,g=Geometry(),optics=op,boundary_mode='cantilever_refined',refinement=standard,sensitivity=True)
        sv=np.linalg.svd(state['force_jacobian'][:,[0,2]]*1e-7,compute_uv=False)
        close(sv,[float(row['singular_max']),float(row['singular_min'])])
        close(state['captured_power_fraction'],float(row['captured_power']))
    print('Verified changed-condition and finite-optics nonlinear held-out inverses and sensitivity envelope.',flush=True)

    # Recompute the stated proxy without accepting CSV proxy values as evidence.
    z=cantilever_loads(1e-7,0,3e-8,10e-6,g,1e-7)['z'];lam=torsion_decay(g)
    root_rows=read_csv('root_global_and_laser_region.csv');root_checks={}
    for kind in ['exponential','smooth']:
        values=[];working=[]
        for row in (r for r in root_rows if r['profile']==kind):
            x=float(row['x']);s=x+.5;c=cantilever_curvature(x,*z[:3]).real
            f,fp,_,third,_=root_profile(s,lam,kind);fb=1-(1+lam*s)*np.exp(-lam*s)
            proxy=gamma_b(g)*(z[0]*(fb-1)*c+(z[3]*third+z[0]*fb*z[3]*fp)*.08)
            close(proxy,float(row['root_balance_proxy']))
            values.append(abs(proxy))
            if .1<=x<=.45:working.append(abs(proxy))
        m=dict(global_max_abs_proxy=max(values),laser_region_max_abs_proxy=max(working))
        for key,val in m.items():close(val,summary['root_audit'][kind][key])
        root_checks[kind]=m
    a=RefinedSurface(z,g,Refinement(root_layer='smooth',shear_torsion_coupling=False)).evaluate(.4,.04)['normal']
    b=RefinedSurface(z,g,Refinement(root_layer='exponential',shear_torsion_coupling=False)).evaluate(.4,.04)['normal']
    angle=float(np.arctan2(np.linalg.norm(np.cross(a,b)),a@b))
    close(angle,summary['root_audit']['laser_normal_difference_rad'],atol=1e-16)

    # The calibrated map has its own full implicit optical Jacobian check.
    jac_checks=[]
    for geom,cfg,opt,zz in [(g,configs['calibrated_refined'],Optics(),np.array([.2,.06,.002,.002])),
                           (Geometry(),standard,op,np.array([.01,.003,.0001,.0001]))]:
        kw=dict(g=geom,optics=opt,boundary_mode='cantilever_refined',refinement=cfg,ray_mode='space_fixed',y=.04)
        analytic=forward(zz,sensitivity=True,**kw)['jacobian'];h=1e-7
        fd=np.column_stack([(forward(zz+np.eye(4)[j]*h,**kw)['signal']-forward(zz-np.eye(4)[j]*h,**kw)['signal'])/(2*h) for j in range(4)])
        error=float(np.max(abs(analytic-fd)));assert error<1e-6
        jac_checks.append(dict(thickness_m=geom.thickness,max_abs_full_jacobian_error=error))

    final=recomputed['calibrated_refined']
    assert final['FT_RMSE_N']<1e-9 and final['max_mu_error']<=.01
    assert held_metrics['FT_RMSE_N']<1e-9 and held_metrics['max_mu_error']<=.01
    assert all(summary['targets'].values())
    baseline=(ROOT/'results/stage1_tests_reference.txt').read_bytes()
    assert (ROOT/'tests/test_physics.py').read_bytes().startswith(baseline)
    test_log=(ROOT/'results/test_run.txt').read_text();match=re.search(r'(\d+) passed',test_log)
    assert match and int(match[1])>=43 and 'failed' not in test_log
    # Stage four replaces the active paper. Audit the preserved third-stage
    # manuscript with its original numerical checks and unchanged figures.
    paper=ROOT/'archive/stage3_before_stage4/manuscript' if (ROOT/'results/stage4/frozen_design.json').exists() else ROOT/'manuscript'
    artifacts=[ROOT/p for p in ['README.md','src/refined.py','analyze_experiment.py',
        'examples/instrument.schema-example.json','examples/measured_wedge_header.csv',
        'docs/06_第三阶段精化模型与光学推导.md','docs/07_第三阶段独立验证与论文结果.md']]+[paper/'main.tex',paper/'main.pdf']
    for name in ['09_transverse_refinement_and_blind_ablation','10_root_layer_global_vs_laser_region','11_finite_aperture_gap_and_sensitivity_envelope']:
        for ext in ['png','svg']:artifacts.append(ROOT/'figures'/f'{name}.{ext}')
    for p in artifacts:assert p.is_file() and p.stat().st_size>20,p
    tex=(paper/'main.tex').read_text();assert '@@' not in tex and 'images/' in tex
    for p in (paper/'images').glob('*.png'):assert p.read_bytes()==(ROOT/'figures'/p.name).read_bytes()
    assert (paper/'main.pdf').stat().st_mtime>=(paper/'main.tex').stat().st_mtime
    from pypdf import PdfReader
    pdf=PdfReader(paper/'main.pdf');pdf_text='\n'.join(p.extract_text() for p in pdf.pages)
    assert len(pdf.pages)>=6 and '0.214478' in pdf_text and '@@' not in pdf_text
    assert 'Overfull' not in (ROOT/'results/manuscript_compile_log.txt').read_text()
    audit=dict(status='verified_numerical_targets_with_disclosed_calibration_and_residuals',
        tests_passed=int(match[1]),original_16_tests_unchanged=True,
        calibration_checks=calibration_checks,nonlinear_saved_states=states,
        all_47_inverses_recomputed=inverse_checks,ablation_metrics=recomputed,
        changed_wedge_metrics=held_metrics,finite_optics_metrics=finite_metrics,
        root_proxy_recomputed=root_checks,calibrated_full_jacobian_checks=jac_checks,
        targets=dict(FT_RMSE_below_1nN=True,mu_error_at_most_001=True),
        manuscript_pages=len(pdf.pages),stage2_rechecked_states=len(stage2['saved_independent_plate_solutions_rechecked']),
        artifact_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts},
        limitations=['No hardware validation','Final calibrated hybrid uses separate zero-load linear plate compliance',
                     'Pure mechanical FT RMSE is 1.188 nN and misses the target',
                     'FvK calibration and blind models share an isotropic material family',
                     'Smooth root global proxy increases; no rigorous remote-error theorem',
                     'Finite-aperture normalization does not recover saturated sensitivity'])
    (RES/'completion_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    print(f'Verified {len(states)} nonlinear states, {len(inverse_checks)} inverses, 8 linear calibration states, both target gates and {len(pdf.pages)} manuscript pages.')
    return audit


if __name__=='__main__':verify()
