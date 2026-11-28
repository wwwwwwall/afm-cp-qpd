"""Derived evidence tables; no fitting or post-confirmation parameter changes."""
import json,subprocess,platform
import numpy as np
from cpqpd.cp_qpd import Geometry,Optics,force_forward,optical_readout
from cpqpd.refined import RefinedSurface,load_compliance
from stage4_support import ROOT,RES,restore,config_ref,csv_write,write_json,sha,metrics


def derive():
    # Fixed laboratory beam drift, recovered from the new raw confirmation
    # coefficients, with a material-following counterfactual for comparison.
    drift=[];cache={}
    specs=json.loads((RES/'frozen_design.json').read_text())['confirmation_specs']
    for spec in specs:
        sol=restore(RES/'states'/f"{spec['id']}.npz",cache);g=sol.plate.g;op=Optics(**spec['optics'])
        fixed=sol.optical_signal(x=spec['x'],y=spec['y'],optics=op)
        moving=sol.optical_signal(x=spec['x'],y=spec['y'],optics=op,ray_mode='material_tracking')
        for method in ['independent_plate','mechanical_refined','low_rank_calibrated','calibrated_refined']:
            if method=='independent_plate':a,b=fixed,moving
            else:
                kw=dict(g=g,optics=op,x=spec['x'],y=spec['y'],thermal_preload=spec['preload'],boundary_mode='cantilever_refined',refinement=config_ref(method,g))
                a=force_forward(sol.loads['fn'],sol.loads['ft'],**kw)
                b=force_forward(sol.loads['fn'],sol.loads['ft'],ray_mode='material_tracking',**kw)
            drift.append(dict(condition=spec['id'],method=method,dx_m=float(a['spot_drift'][0]*g.length),dy_m=float(a['spot_drift'][1]*g.length),
                fixed_minus_material_vertical=float(a['signal'][0]-b['signal'][0]),fixed_minus_material_lateral=float(a['signal'][1]-b['signal'][1])))
    csv_write(RES/'fixed_beam_drift.csv',drift)
    # Full spatial position/normal map restored directly from raw FE coefficients.
    rows=[];cache={};sources=json.loads((RES/'boundary_sources.json').read_text())
    for source in sources:
        sol=restore(ROOT/source['file'],cache);g=sol.plate.g
        for s in np.linspace(0,1,101):
            for y in np.linspace(-g.width/(2*g.length),g.width/(2*g.length),21):
                state=sol.evaluate(s-.5,y)
                rows.append(dict(case=source['case'],nx=source['nx'],ny=source['ny'],s=s,y=y,
                    rX_m=state['position'][0],rY_m=state['position'][1],rZ_m=state['position'][2],
                    nX=state['normal'][0],nY=state['normal'][1],nZ=state['normal'][2],
                    wx=state['slopes'][0],wy=state['slopes'][1]))
    csv_write(RES/'boundary_full_position_normal_maps.csv',rows)
    # Noisy joint and single-factor tolerances by exact physical condition.
    rr=json.loads((RES/'robustness_results.json').read_text());jobs=json.loads((RES/'robustness_jobs.json').read_text())
    grouped=[]
    for protocol in sorted(set(r['protocol'] for r in rr)):
        for method in sorted(set(r['method'] for r in rr)):
            for condition in sorted(set(r['condition_id'] for r in rr if r['protocol']==protocol)):
                subset=[r for r in rr if r['protocol']==protocol and r['method']==method and r['condition_id']==condition]
                if subset:grouped.append(dict(protocol=protocol,method=method,condition=condition,**metrics(subset)))
    write_json(RES/'robustness_by_condition.json',grouped)
    factors=[]
    for name in ['laser_x','laser_y','thickness','tip_height','detector_roll']:
        for method in ['mechanical_refined','low_rank_calibrated','calibrated_refined']:
            for level in [-1.,-.5,0.,.5,1.]:
                subset=[r for r in rr if r['protocol']=='one_factor_noiseless' and r['factor']==name and r['level']==level and r['method']==method]
                factors.append(dict(factor=name,method=method,level=level,**metrics(subset)))
    write_json(RES/'robustness_factor_metrics.json',factors)
    # Finite-load counterfactual optical contributions. These mixtures are only
    # diagnostics; deployed maps always use position and normal from same field.
    contribution=[]
    for label,h in [('thin',.3e-6),('standard',1e-6)]:
        g=Geometry(thickness=h);op=Optics(waist=.02 if label=='thin' else .0005,aperture_half_width=.0015,quadrant_gap=30e-6,roll_deg=3)
        base=force_forward(100e-9,30e-9,g=g,optics=op,boundary_mode='cantilever_refined',thermal_preload=100e-9)
        for name in ['low_rank_calibrated','calibrated_refined']:
            full=force_forward(100e-9,30e-9,g=g,optics=op,boundary_mode='cantilever_refined',thermal_preload=100e-9,refinement=config_ref(name,g))
            pos={**base,'position':full['position']};normal={**base,'normal':full['normal']}
            p=optical_readout(pos,.4,.04,g,op)['signal'];n=optical_readout(normal,.4,.04,g,op)['signal']
            for axis in range(2):contribution.append(dict(geometry=label,method=name,channel=axis,
                baseline_signal=base['signal'][axis],full_signal=full['signal'][axis],
                position_contribution=p[axis]-base['signal'][axis],normal_contribution=n[axis]-base['signal'][axis],
                nonlinear_interaction=full['signal'][axis]-p[axis]-n[axis]+base['signal'][axis],
                note='Diagnostic mixed states only; not separate deployed corrections'))
    csv_write(RES/'finite_load_signal_contributions.csv',contribution)
    # Read-only provenance ledger: current run implementation and exact source files.
    files=[p for p in ROOT.glob('*.py')]+[p for p in (ROOT/'src').glob('*.py')]+[p for p in (ROOT/'tests').glob('*.py')]
    files += list((ROOT/'docs/stage4_contract').glob('*'))
    files += [ROOT/'docs/stage4_noise_addendum.md']
    write_json(RES/'run_version.json',dict(source_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},
        contract_sha256=sha(RES/'frozen_design.json'),platform=platform.platform(),
        hardware=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
        provenance='Confirmation frozen before truth; postprocessing only derives diagnostics, does not change model',
        source_versions='baseline/source_sha256.json plus archive/stage3_before_stage4 preserve earlier version'))
    manifest=[]
    for folder,role in [(ROOT/'results/stage2','historical_development'),(ROOT/'results/stage3','historical_or_linear_calibration'),(RES/'states','new_independent_FvK_states')]:
        for p in sorted(folder.glob('*.npz')):manifest.append(dict(path=str(p.relative_to(ROOT)),role=role,sha256=sha(p),bytes=p.stat().st_size))
    write_json(RES/'data_source_manifest.json',manifest)
    # Verified literature metadata, kept separate from method-generated evidence.
    references=[]
    for i in [0,1,2,3]:
        path=ROOT/f'sources/stage4/crossref_query_{i}.json';entry=json.loads(path.read_text())['message']['items'][0]
        references.append(dict(title=entry['title'][0],authors=[a.get('given','')+' '+a['family'] for a in entry['author']],
            year=entry['published']['date-parts'][0][0],journal=entry['container-title'][0],volume=entry.get('volume'),pages=entry.get('page',entry.get('article-number')),
            DOI=entry['DOI'],metadata_source=str(path.relative_to(ROOT)),source_sha256=sha(path),
            role={0:'force calibration and wedge projection',1:'CP theoretical source',2:'plate elastic framework',3:'improved wedge method'}[i]))
    write_json(RES/'verified_references.json',references)
    print('Derived full-field maps, factor tolerances, source ledger and checked bibliography.',flush=True)


if __name__=='__main__':derive()
