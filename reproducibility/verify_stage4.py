"""Fourth-stage evidence audit from raw states, public measurements and sources.

--light checks frozen linear calibration and historical inverses. Default full
rechecks all new equilibrium coefficients, confirmation inverses, all metrics,
noise streams, scan registration/CSV adapter, field extraction and timing n.
No successful-summary flag substitutes for recomputation.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import argparse,json,hashlib,re
import numpy as np
from cpqpd.cp_qpd import Geometry,Optics,quadrant_response,force_forward
from stage4_support import (ROOT,RES,METHODS,sha,write_json,csv_read,restore,jobs_run,metrics,join_truth,model_kw)


def equal(a,b,atol=1e-13,rtol=1e-9):np.testing.assert_allclose(a,b,atol=atol,rtol=rtol)


def recompute_metrics(stem):
    rows=json.loads((RES/f'{stem}_results.json').read_text());saved=json.loads((RES/f'{stem}_metrics.json').read_text())
    if stem=='historical':
        for m in METHODS:assert metrics([r for r in rows if r['method']==m])==saved[m]
    else:
        for protocol,v in saved.items():
            for method in METHODS:assert metrics([r for r in rows if r['method']==method and r['protocol']==protocol])==v[method]
    return rows


def verify(light=False,workers=2):
    from stage4_audit_helpers import linear_selection,boundary_fields,uncertainty,diagnostic_contributions,scan_inverse_checks,fixed_noise_checks
    source_paths=[*ROOT.glob('*.py'),*(ROOT/'src').glob('*.py'),*(ROOT/'tests').glob('*.py')]
    started_hashes={str(p.relative_to(ROOT)):sha(p) for p in source_paths}
    frozen=json.loads((RES/'frozen_design.json').read_text())
    for p,digest in frozen['frozen_sha256'].items():assert sha(ROOT/p)==digest,('frozen source changed',p)
    for label in ['thin','standard']:
        data=json.loads((RES/f'compact_{label}.json').read_text());meta=data['metadata']
        assert not meta['nonlinear_data_read'] and not meta['nonlinear_blind_data_used']
        assert sha(ROOT/f'results/stage3/linear_compliance_{label}.npz')==meta['source_sha256']
        assert meta['input_load_basis']==['p','qQ','qM','t_inf']
        assert len(data['coefficients'])==4 and meta['selection']['linear_selection_passed']
        assert not any(k in data for k in ['grid','mesh','linear_plate_coefficients'])
    linear_selection()
    hist=recompute_metrics('historical')
    # Re-run public-measurement inverses; true loads only join after the call.
    checked=[]
    for stem in ['historical']+([] if light else ['confirmation']):
        jobs=json.loads((RES/f'{stem}_jobs.json').read_text());saved=json.loads((RES/f'{stem}_results.json').read_text())
        for j in jobs:
            assert not any(k in j['measurement'] for k in ['N','mu','fn','ft','true_mu','true_FN_N'])
        rerun=jobs_run(jobs,workers)
        for a,b in zip(rerun,saved):
            assert a['status']==b['status']
            for key in ['FN_N','FT_N','mu','captured_power','singular_min']:
                if a[key] is None:assert b[key] is None
                else:equal(a[key],b[key],atol=2e-13 if key not in ['FN_N','FT_N'] else 2e-16)
        checked.append(dict(dataset=stem,public_inverses_recomputed=len(rerun)))
    if light:
        write_json(RES/'light_audit.json',dict(frozen_sources=True,linear_only=True,checks=checked,historical_metrics_recomputed=True))
        print('Light audit passed: linear source isolation, frozen scalars and45 historical inverses.');return
    states=[];cache={}
    for path in sorted((RES/'states').glob('*.npz')):
        sol=restore(path,cache);p=sol.plate;l=sol.loads
        assert l['moment_convention']=='cross_product' and l['nonlinear']
        ext=p.load_vector(l['fn'],l['fl'],l['ft'],l['tip_height'],l['thermal_preload'])
        _,grad=p.energy_gradient_hessian(sol.coefficients,ext)
        residual=float(np.linalg.norm(grad*p.preconditioner)/max(np.linalg.norm(ext*p.preconditioner),1e-12))
        assert residual<2e-9,(path,residual)
        states.append(dict(file=str(path.relative_to(ROOT)),sha256=sha(path),equilibrium_residual=residual))
    print(f'Recomputed {len(states)} saved independent nonlinear FE equilibria.',flush=True)
    specs=frozen['confirmation_specs'];truth=json.loads((RES/'confirmation_truth.json').read_text());rng=np.random.default_rng(20261129)
    from stage4_demo import validity
    for spec,t in zip(specs,truth):
        assert sha(ROOT/t['source'])==t['source_sha256']
        sol=restore(ROOT/t['source'],cache);state=sol.optical_signal(x=spec['x'],y=spec['y'],optics=Optics(**spec['optics']))
        equal(state['signal'],t['clean_signal']);np.testing.assert_array_equal(rng.normal(0,1e-5,2),t['noise'])
        equal([sol.loads['fn'],sol.loads['ft']],[t['fn'],t['ft']],atol=1e-22)
        diag=validity(sol,state)
        for key in diag:
            if isinstance(diag[key],bool):assert diag[key]==t[key]
            else:equal(diag[key],t[key],atol=1e-10)
        print(f"Confirmation raw signal, noise and stability verified: {spec['id']}",flush=True)
    confirmation=recompute_metrics('confirmation');robust=recompute_metrics('robustness')
    # Confirm stored compression gates from recomputed force errors, including
    # a failed gate as a permissible scientific negative outcome.
    cm=json.loads((RES/'confirmation_metrics.json').read_text())
    for protocol,v in cm.items():
        for axis in ['FN','FT']:
            a=v['low_rank_calibrated'][axis+'_RMSE'];b=v['calibrated_refined'][axis+'_RMSE']
            assert v['compression_gate'][axis]==(a<=b+max(.2*b,.05e-9))
    # Frozen mismatch protocol: verify every observation changed only config.
    jobs=json.loads((RES/'robustness_jobs.json').read_text());rtruth=json.loads((RES/'robustness_truth.json').read_text());byid={t['id']:t for t in rtruth}
    for j in jobs:
        if j['protocol'] in ['one_factor_noiseless','joint_noiseless']:
            equal(j['measurement']['signal'],byid[j['id']]['clean_signal'],atol=0,rtol=0)
            assert j['measurement']['compliance_policy']=='frozen_reference'
    assert any(r['status']!='accepted' for r in robust if r['protocol']=='failure_stress')
    assert len(robust)==len(jobs) # no deletion, including missing estimates
    # Recompute a stratified subset of mismatch inverses and ALL failed probes.
    subset=[j for i,j in enumerate(jobs) if i%23==0 or j['protocol']=='failure_stress']
    rerun=jobs_run(subset,workers);lookup={(r['id'],r['method']):r for r in robust}
    for r in rerun:
        old=lookup[r['id'],r['method']];assert r['status']==old['status']
        if r['FN_N'] is not None:equal([r['FN_N'],r['FT_N'],r['mu']],[old['FN_N'],old['FT_N'],old['mu']],atol=2e-12)
    checked.append(dict(dataset='robustness',inverses_recomputed=len(subset),all_saved_metrics_recomputed=True))
    checked.append(dict(dataset='fixed_mismatch_noise_control',all_inverses_recomputed=fixed_noise_checks(workers)))
    # Direct full plate field recovery, slopes and dimensional twist formula.
    from stage4_fields import field_at
    fields=csv_read(RES/'boundary_plate_fields.csv');sources=json.loads((RES/'boundary_sources.json').read_text())
    for source in sources:
        sol=restore(ROOT/source['file'],cache)
        rr=[r for r in fields if int(r['case'])==source['case'] and int(r['nx'])==source['nx']]
        for row in rr[::15]+rr[-1:]:
            fresh=field_at(sol,float(row['s']))
            for key,value in fresh.items():equal(value,float(row[key]),atol=1e-10)
    errors=csv_read(RES/'boundary_model_errors.csv');ranges=json.loads((RES/'boundary_working_ranges.json').read_text())
    boundary_fields(cache)
    for r in ranges:
        rr=[e for e in errors if int(e['case'])==r['case'] and e['model']==r['model']]
        equal(r['global_proxy_peak'],max(float(e['root_balance_full_width_abs_peak']) for e in rr))
        equal(r['reference_section_proxy_peak'],max(abs(float(e['root_balance_proxy'])) for e in rr))
        good=np.array([abs(float(e['displacement_error_m']))<1e-7 and float(e['normal_angle_error_rad'])<1e-3 and abs(float(e['phi_error_rad']))<1e-4 for e in rr])
        valid=np.logical_and.accumulate(good[::-1])[::-1]
        assert r['suffix_start_s']==(float(rr[np.flatnonzero(valid)[0]]['s']) if valid.any() else None)
    # Shared mechanics/optics comparison supplemented with independent Gaussian
    # integration; these tests do NOT establish an independent optical apparatus.
    from scipy.integrate import quad
    op=Optics(waist=.0005,aperture_half_width=.0015,quadrant_gap=30e-6)
    for pos in [-.0014,-.0003,0,.0006,.0014]:
        r=quadrant_response([pos,.0001],op);prob=[]
        for x in [pos,.0001]:
            rho=lambda u:np.sqrt(2/np.pi)/op.waist*np.exp(-2*(u-x)**2/op.waist**2)
            prob.append([quad(rho,-.0015,-15e-6,epsabs=1e-14)[0],quad(rho,15e-6,.0015,epsabs=1e-14)[0]])
        equal(r['quadrant_currents'],np.outer(*prob),atol=2e-13)
    # Scan states are all true FE nodes. Recreate noise and calibrated voltages.
    from stage4_scan import colored_noise,loop_metrics
    static=json.loads((RES/'scan_static_truth.json').read_text());measure=json.loads((RES/'scan_measurements_with_noise.json').read_text())
    protocol=json.loads((RES/'scan_protocol.json').read_text());assert protocol['static_nodes_solved']==42 and protocol['interpolated_nodes']==0
    for st in static:
        sol=restore(ROOT/st['source'],cache);out=sol.optical_signal(x=.35,y=.035,optics=Optics(waist=.0005,aperture_half_width=.0015,quadrant_gap=30e-6,roll_deg=3))
        equal(out['signal'],st['clean_signal']);equal(out['quadrant_currents'],st['quadrant_currents'])
    M=np.array(protocol['voltage_transform']['matrix']);offset=np.array(protocol['voltage_transform']['offset'])
    for rep in range(3):
        white,drift=colored_noise(42,.02,20261127+rep)
        for i,row in enumerate([m for m in measure if m['trajectory']==rep]):
            equal([row['white_vertical'],row['white_lateral']],white[i]);equal([row['drift_vertical'],row['drift_lateral']],drift[i])
            signal=M@(np.array([row['V_vert'],row['V_lat']])-offset)
            equal(signal,np.array(static[i]['clean_signal'])+white[i]+drift[i])
    scan_results=json.loads((RES/'scan_results.json').read_text());scan_truth=json.loads((RES/'scan_truth.json').read_text());sm=json.loads((RES/'scan_metrics.json').read_text())
    uncertainty(confirmation,scan_results)
    diagnostic_contributions(cache)
    nscan=scan_inverse_checks(scan_results,workers)
    checked.append(dict(dataset='scan',stratified_nonlinear_fits=nscan,linear_controls_recomputed=252))
    for method,value in sm.items():assert metrics([r for r in scan_results if r['method']==method])==value
    loop=loop_metrics(scan_results,scan_truth);stored=csv_read(RES/'synthetic_scan_loops.csv');assert len(loop)==len(stored)
    for a,b in zip(loop,stored):
        if a['status']=='ok':equal([a['friction_halfwidth_N'],a['friction_midline_N']],[float(b['friction_halfwidth_N']),float(b['friction_midline_N'])],atol=1e-20)
    # CSV adapter re-run (public measurement/config only) into audit directory.
    from cpqpd.cli import analyze
    folder=RES/'synthetic_scan_interface';adapter=analyze(folder/'synthetic_instrument.json',folder/'synthetic_quasi_static_voltages.csv',RES/'audit/synthetic_reconstructed.csv')
    old=csv_read(folder/'synthetic_reconstructed.csv');assert len(adapter)==len(old)==126
    for a,b in zip(adapter,old):
        assert a['status']==b['status']
        if a['status']=='reconstructed':equal([a['FN_N'],a['FT_N'],a['mu']],[float(b['FN_N']),float(b['FT_N']),float(b['mu'])],atol=2e-12)
    assert all(not any(k in r for k in ['true_mu','true_FN_N','N_guess_N','mu_guess']) for r in csv_read(folder/'synthetic_quasi_static_voltages.csv'))
    # Timing sample counts, actual observations and independent plate residuals.
    timing=csv_read(RES/'timing_samples.csv');ts=json.loads((RES/'timing_summary.json').read_text())
    from stage4_efficiency import distribution
    for method in METHODS:
        for cat in ['static_forward','forward_full_Jacobian','cold_initial_inverse','warm_initial_inverse']:
            vals=[float(r['seconds']) for r in timing if r['method']==method and r['category']==cat]
            assert len(vals)>=50
            for key,val in distribution(vals).items():equal(val,ts['distributions'][method+'_'+cat][key],atol=1e-15)
    fe=[r for r in timing if r['method']=='independent_plate'];assert len(fe)>=5
    assert all(float(r['equilibrium_residual'])<2e-9 for r in fe)
    assert not ts['hard_realtime_claim']
    # Physical invariant tests and original baseline prefix.
    testtext=(RES/'test_run.txt').read_text();assert 'failed' not in testtext and re.search(r'\d+ passed',testtext)
    assert (ROOT/'tests/test_physics.py').read_bytes().startswith((ROOT/'results/stage1_tests_reference.txt').read_bytes())
    artifacts=[ROOT/'docs/08_第四阶段验证与投稿候选稿报告.md',ROOT/'manuscript/main.tex',ROOT/'manuscript/main.pdf',ROOT/'README.md']
    for path in artifacts:assert path.is_file()
    from pypdf import PdfReader
    pdf=PdfReader(ROOT/'manuscript/main.pdf');text='\n'.join(p.extract_text() for p in pdf.pages)
    assert 'calibration' in text.lower() and 'synthetic' in text.lower() and '@@' not in text
    assert 'Overfull' not in (RES/'manuscript_compile_log.txt').read_text()
    visual=json.loads((RES/'manuscript_visual_qa.json').read_text());assert visual['sha256']==sha(ROOT/'manuscript/main.pdf')
    assert all(visual['layout_checks'].values())
    version=json.loads((RES/'run_version.json').read_text())
    for p,digest in version['source_sha256'].items():assert sha(ROOT/p)==digest,('source version drift',p)
    for p,digest in started_hashes.items():assert sha(ROOT/p)==digest,('implementation changed during audit',p)
    for entry in json.loads((RES/'data_source_manifest.json').read_text()):assert sha(ROOT/entry['path'])==entry['sha256']
    for stem in ['01_probe_and_reduction','02_boundary_and_mesh','03_compression_and_confirmation','04_regime_and_observability','05_fixed_calibration_robustness','06_synthetic_quasistatic_scan','07_optics_and_derivatives','08_computation','09_fixed_beam_drift']:
        for ext in ['svg','pdf','png']:assert (ROOT/'figures/stage4'/f'{stem}.{ext}').stat().st_size>100
    write_json(RES/'completion_audit.json',dict(status='key_stage4_numerical_evidence_recomputed',frozen_sources=True,checks=checked,
        nonlinear_equilibria=states,confirmation_conditions=len(truth),scan_nodes=len(static),scan_samples=len(adapter),
        robustness_attempts=len(robust),timing_fast_n=50,timing_FE_n=len(fe),
        metrics_recomputed=True,optics_independent_integral=True,CSV_reconstruction_rerun=True,
        original_tests_prefix_unchanged=True,artifact_sha256={str(p.relative_to(ROOT)):sha(p) for p in artifacts},
        limitations='Numerical FvK family; shared optical readout; empirical working ranges; no hardware or hard real-time claim'))
    print(f'Full stage4 audit passed: {len(states)} FE equilibria, {len(truth)} confirmation conditions, {len(robust)} mismatch attempts, {len(adapter)} CSV samples.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--light',action='store_true');p.add_argument('--workers',type=int,default=2)
    args=p.parse_args();verify(args.light,args.workers)
