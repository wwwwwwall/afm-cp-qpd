"""Serial wall-clock distributions; no plate solution cache is timed."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
import json,time,subprocess,sys
import numpy as np
from cpqpd.cp_qpd import Geometry,Optics,force_forward
from cpqpd.refined import load_compliance,calibrate_compliance,Compliance
from cpqpd.compressed import CompressedCompliance
from cpqpd.plate_benchmark import PlateBenchmark
from stage4_support import ROOT,RES,METHODS,model_kw,inverse_job,public_measurement,runtime_info,write_json,csv_write


def distribution(values):
    a=np.asarray(values)
    return dict(n=len(a),mean_s=float(np.mean(a)),std_s=float(np.std(a,ddof=1)) if len(a)>1 else 0.,
                median_s=float(np.median(a)),P95_s=float(np.percentile(a,95)),observed_max_s=float(np.max(a)))


def benchmark():
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):_benchmark()


def _benchmark():
    specs=json.loads((RES/'frozen_design.json').read_text())['confirmation_specs']
    truth=json.loads((RES/'confirmation_truth.json').read_text())[0];spec=specs[0]
    obs=public_measurement(spec,truth['clean_signal']);records=[];summary={};accuracy={}
    for method in METHODS:
        kw=model_kw(obs,method)
        for category,sensitivity in [('static_forward',False),('forward_full_Jacobian',True)]:
            values=[]
            for i in range(50):
                start=time.perf_counter();out=force_forward(truth['fn']*(1+1e-4*np.sin(i)),truth['ft'],sensitivity=sensitivity,**kw)
                dt=time.perf_counter()-start;values.append(dt);records.append(dict(method=method,category=category,repeat=i,seconds=dt,success=True))
            summary[method+'_'+category]=distribution(values)
        accuracy[method]=dict(signal_norm_error=float(np.linalg.norm(out['signal']-truth['clean_signal'])),note='same reference condition; output varies slightly in timing workload')
        for category in ['cold_initial_inverse','warm_initial_inverse']:
            values=[];previous=[.7,.2]
            for i in range(50):
                measurement=dict(obs,signal=(np.array(obs['signal'])+np.array([np.sin(i),np.cos(i)])*1e-6).tolist())
                if category=='warm_initial_inverse':measurement['initial']=previous
                else:load_compliance.cache_clear()
                start=time.perf_counter();fit=inverse_job(dict(id=str(i),method=method,measurement=measurement));dt=time.perf_counter()-start
                assert fit['status']=='accepted',(method,category,i,fit)
                values.append(dt);records.append(dict(method=method,category=category,repeat=i,seconds=dt,success=True))
                th=np.deg2rad(spec['angle']);n=fit['FN_N']*np.cos(th)-fit['FT_N']*np.sin(th);previous=[n/1e-7,fit['mu']]
            summary[method+'_'+category]=distribution(values)
        print(f'Timing {method}: 200 valid serial online calls.',flush=True)
    # Read/parse calibration independently of lru cache, 50 each.
    for name,constructor,path in [('grid_load',Compliance,ROOT/'results/stage3/linear_compliance_thin.npz'),('compact_load',CompressedCompliance,RES/'compact_thin.json')]:
        values=[]
        for i in range(50):
            start=time.perf_counter();constructor(path);dt=time.perf_counter()-start;values.append(dt)
            records.append(dict(method=name,category='file_load_and_basis_init',repeat=i,seconds=dt,success=True))
        summary[name]=distribution(values)
    # FE assembly and solves, with genuine fresh-zero Newton states each time.
    start=time.perf_counter();plate=PlateBenchmark(Geometry(**spec['geometry']),24,8);assembly=time.perf_counter()-start
    fe=[]
    for i in range(5):
        start=time.perf_counter();sol=plate.solve(truth['fn']*(.9+.05*i),ft=truth['ft'],thermal_preload=spec['preload'])
        dt=time.perf_counter()-start;fe.append(dt)
        records.append(dict(method='independent_plate',category='static_forward_solve',repeat=i,seconds=dt,success=sol.log[-1]['relative_residual']<2e-9,
                            equilibrium_residual=sol.log[-1]['relative_residual'],ndof=plate.ndof))
    summary['independent_plate_static']=distribution(fe)
    start=time.perf_counter();calibrate_compliance(RES/'timing_grid_calibration.npz',Geometry(**spec['geometry']));calibration=time.perf_counter()-start
    imports=[]
    for _ in range(5):
        start=time.perf_counter();subprocess.run([sys.executable,'-c','import cpqpd.cp_qpd,cpqpd.refined,cpqpd.compressed'],cwd=ROOT,check=True,capture_output=True);imports.append(time.perf_counter()-start)
    summary['fresh_process_import']=distribution(imports)
    write_json(RES/'timing_summary.json',dict(hardware_software=runtime_info(),distributions=summary,plate_assembly_seconds=assembly,
        zero_preload_four_response_calibration_seconds=calibration,compression_selection_seconds=json.loads((RES/'compression_selection.json').read_text())['thin']['elapsed_seconds'],
        model_accuracy=accuracy,protocol='serial single BLAS thread; no output cache; cold initial includes calibration load; warm starts previous fit',
        comparison='plate forward / reduced forward only; no plate inversion implemented',hard_realtime_claim=False,
        cold_initial='constant (.7,.2), compliance file cache cleared; process already imported',warm_initial='previous public-measurement solution; new signal each iteration'))
    csv_write(RES/'timing_samples.csv',records)
