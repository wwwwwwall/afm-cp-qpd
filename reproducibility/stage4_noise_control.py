"""Matched fixed-mismatch noise control; see predeclared supplementary protocol."""
import json
import numpy as np
from stage4_support import RES,METHODS,public_measurement,jobs_run,join_truth,metrics,write_json


def noise_control(workers=2):
    from stage4_demo import perturb_observation
    specs=json.loads((RES/'frozen_design.json').read_text())['confirmation_specs']
    truth0=json.loads((RES/'confirmation_truth.json').read_text())
    delta=np.random.default_rng(20261125).uniform(-1,1,(24,5))[0]*[5e-6,3e-6,.05,.1,1.]
    rng=np.random.default_rng(20261130);jobs=[];truth=[]
    for ci in [0,1,8,9]:
        t=truth0[ci]
        for repeat in range(-1,6):
            noise=np.zeros(2) if repeat==-1 else rng.normal(0,1e-5,2)
            ident=f'fixed_noise_{ci}_{repeat}'
            obs=perturb_observation(public_measurement(specs[ci],np.array(t['clean_signal'])+noise),delta)
            truth.append(dict(t,id=ident,noise=noise.tolist(),repeat=repeat))
            for method in METHODS:jobs.append(dict(id=ident,condition_id=t['id'],method=method,measurement=obs,
                protocol='fixed_mismatch_noiseless' if repeat==-1 else 'fixed_mismatch_white_repeats',repeat=repeat))
    result=join_truth(jobs_run(jobs,workers),truth,jobs)
    grouped={p:{m:metrics([r for r in result if r['protocol']==p and r['method']==m]) for m in METHODS}
             for p in ['fixed_mismatch_noiseless','fixed_mismatch_white_repeats']}
    for stem,value in [('jobs',jobs),('truth',truth),('results',result),('metrics',grouped),('protocol',dict(fixed_delta=delta.tolist(),noise_seed=20261130,
        white_sigma=1e-5,truth_indices=[0,1,8,9],technical_repeats_per_condition=6,
        provenance='Supplement declared in docs/stage4_noise_addendum.md before new noise inversion; no model changes',
        original_combined_group='Joint perturbation + noise draws; not a pure-noise comparison'))]:write_json(RES/f'noise_control_{stem}.json',value)
    print('Fixed-mismatch pure-noise control: 4 clean + 24 technical measurements, 84 inverse attempts.',flush=True)


if __name__=='__main__':noise_control()
