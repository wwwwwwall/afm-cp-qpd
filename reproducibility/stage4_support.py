"""Stage-four protocols, source ledger, metrics and inverse jobs.

Truth never enters inverse_job; evaluation joins truth after reconstruction.
"""
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import csv,hashlib,json,time,os
import numpy as np
from cpqpd.cp_qpd import Geometry, Optics, force_forward
from cpqpd.cantilever import constrained_inverse,wedge_loads
from cpqpd.refined import Refinement
from cpqpd.plate_benchmark import PlateBenchmark,PlateSolution
from cpqpd.evaluation import csv_write,csv_read,metrics  # re-exported for stage scripts

ROOT=Path(__file__).resolve().parent;RES=ROOT/'results/stage4'
METHODS=['mechanical_refined','low_rank_calibrated','calibrated_refined']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def config_ref(method,g,tip_height=1e-5,policy='strict'):
    label='thin' if g.thickness<.5e-6 else 'standard'
    if method=='low_rank_calibrated':path=RES/f'compact_{label}.json'
    elif method=='calibrated_refined':path=ROOT/f'results/stage3/linear_compliance_{label}.npz'
    else:path=None
    return Refinement(compliance=str(path) if path else None,tip_height=tip_height,compliance_policy=policy)


def model_kw(measurement,method):
    g=Geometry(**measurement['geometry']);kw=dict(g=g,optics=Optics(**measurement['optics']),x=measurement['x'],y=measurement['y'],
        tip_height=measurement['tip_height'],thermal_preload=measurement['preload'],ray_mode='space_fixed')
    kw['boundary_mode']='cantilever_cp' if method=='CP_baseline' else 'cantilever_refined'
    kw['refinement']=None if method=='CP_baseline' else config_ref(method,g,measurement['tip_height'],measurement.get('compliance_policy','strict'))
    return kw


def inverse_job(job):
    # Public measurement/config only. No true force, N or mu is allowed here.
    obs=job['measurement'];method=job['method'];start=time.perf_counter()
    out=dict(id=job['id'],method=method,status='failed',message='',FN_N=None,FT_N=None,mu=None,
             at_bounds=False,saturated=False,captured_power=None,singular_min=None,condition=None)
    try:
        kw=model_kw(obs,method)
        fit=constrained_inverse(obs['signal'],**kw,constraint='wedge',wedge_angle_deg=obs['angle'],direction=obs['direction'],
                                initial=obs.get('initial',[.7,.2]),sigma=obs.get('sigma',1e-5))
        out.update(FN_N=float(fit['fn']),FT_N=float(fit['ft']),mu=float(fit['parameters'][1]),
                   at_bounds=bool(fit['at_bounds']),saturated=bool(fit['saturation_warning']),
                   captured_power=float(fit['captured_power_fraction']),singular_min=float(fit['force_singular_min']),
                   condition=float(fit['condition']) if np.isfinite(fit['condition']) else None,
                   nfev=fit['nfev'],residual_norm=fit['residual_norm'],message=str(fit['message']))
        if fit['success'] and not fit['at_bounds'] and not fit['saturation_warning']:out['status']='accepted'
        else:out['status']='rejected'
    except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:out['message']=str(exc)
    out['seconds']=time.perf_counter()-start
    return out


def jobs_run(jobs,workers=2):
    if workers==1:return [inverse_job(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:return list(pool.map(inverse_job,jobs,chunksize=2))


def join_truth(results,truth,jobs):
    by_id={r['id']:r for r in truth};jobmap={(j['id'],j['method']):j for j in jobs}
    for r in results:
        t=by_id[r['id']];r.update(true_FN_N=t['fn'],true_FT_N=t['ft'],true_mu=t['mu'])
        job=jobmap[r['id'],r['method']]
        for key in ['protocol','factor','level','condition_id','repeat']:r[key]=job.get(key)
    return results


def save_state(path,sol):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,coefficients=sol.coefficients,geometry_json=json.dumps(sol.plate.g.__dict__),
                        loads_json=json.dumps(sol.loads),log_json=json.dumps(sol.log))


def restore(path,cache=None):
    cache={} if cache is None else cache
    with np.load(path) as d:
        g=Geometry(**json.loads(str(d['geometry_json'])));loads=json.loads(str(d['loads_json']))
        key=(g.thickness,loads['nx'],loads['ny'])
        if key not in cache:cache[key]=PlateBenchmark(g,loads['nx'],loads['ny'])
        return PlateSolution(cache[key],d['coefficients'],json.loads(str(d['log_json'])),loads)


def confirmation_specs():
    rng=np.random.default_rng(20261124);specs=[]
    for label,h in [('thin',.3e-6),('standard',1e-6)]:
        for j in range(8):
            n=rng.uniform(35,115)*1e-9;angle=rng.uniform(-20,20);mu=rng.uniform(.12,.38);sign=(-1)**j
            pre=rng.uniform(0,150 if label=='thin' else 100)*1e-9
            g=replace(Geometry(),thickness=h);op=Optics(waist=.02 if label=='thin' else .0005,aperture_half_width=.0015,quadrant_gap=30e-6,roll_deg=3.)
            specs.append(dict(id=f'confirmation_{label}_{j:02d}',geometry=g.__dict__,optics=op.__dict__,N=n,mu=mu,angle=angle,direction=sign,
                              preload=pre,x=rng.uniform(.12,.43),y=rng.uniform(-.065,.065),tip_height=1e-5))
    return specs


def public_measurement(spec,signal):
    return {k:spec[k] for k in ['geometry','optics','angle','direction','preload','x','y','tip_height']}|dict(signal=np.asarray(signal).tolist(),sigma=1e-5)


def runtime_info():
    import platform,scipy
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        def threadpool_info():return [{"thread_control":"environment variables set1; threadpoolctl unavailable","numpy_config":str(np.show_config(mode="dicts"))}]
    return dict(platform=platform.platform(),machine=platform.machine(),processor=platform.processor(),python=platform.python_version(),
                numpy=np.__version__,scipy=scipy.__version__,cpu_count=os.cpu_count(),threadpools=threadpool_info(),
                tolerances=dict(plate_relative=2e-9,refined_ODE_rtol=3e-13,refined_ODE_atol=2e-15,inverse_xtol=3e-12),
                timing_clock='time.perf_counter',solution_cache=False)
