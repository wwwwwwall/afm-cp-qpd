"""Vector scientific figures from stage-four saved raw evidence."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from stage4_support import ROOT,RES,csv_read
from cpqpd.cp_qpd import Geometry
from cpqpd.cantilever import torsion_decay

OUT=ROOT/'figures/stage4'
COLORS={'mechanical_refined':'#7957A3','low_rank_calibrated':'#B44948','calibrated_refined':'#1C987C','exponential':'#2463A5','quartic':'#D47726','CP_baseline':'#63758A','diagonal':'#B0A05A','constant_J':'#5680B1'}
LABEL={'mechanical_refined':'Mechanical','low_rank_calibrated':'Compact hybrid','calibrated_refined':'Grid hybrid','CP_baseline':'CP baseline','diagonal':'Diagonal','constant_J':'Constant J','exponential':'Exponential','quartic':'Quartic'}


def load(name):return json.loads((RES/name).read_text())


def save(fig,name):
    for ext in ['png','svg','pdf']:fig.savefig(OUT/(name+'.'+ext),dpi=190)
    plt.close(fig)


def plots():
    OUT.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,
        'axes.grid':True,'grid.alpha':.18,'figure.constrained_layout.use':True,'pdf.fonttype':42,'svg.fonttype':'none'})
    # Boundary fields use actual independent FE coefficients; tip curvature
    # singularity remains visible rather than discarded.
    field=csv_read(RES/'boundary_plate_fields.csv');errors=csv_read(RES/'boundary_model_errors.csv');convergence=csv_read(RES/'boundary_mesh_convergence.csv')
    fig,ax=plt.subplots(2,3,figsize=(10.5,7.2))
    for case,ls in [(0,'-'),(1,'--')]:
        f=[r for r in field if int(r['case'])==case and int(r['nx'])==72]
        s=np.array([float(r['s']) for r in f])
        ax[0,0].plot(s,[float(r['w_center_m'])*1e6 for r in f],ls,color='#263238',label=f'Plate load {case+1}')
        ax[0,1].plot(s,[float(r['phi_edge_rad'])*1e3 for r in f],ls,color='#263238')
        ax[0,2].plot(s,[float(r['twist_rate_per_m']) for r in f],ls,color='#263238')
        for model in ['exponential','quartic','low_rank_calibrated','calibrated_refined']:
            rr=[r for r in errors if int(r['case'])==case and r['model']==model]
            x=[float(r['s']) for r in rr]
            ax[0,1].plot(x,[float(r['phi_model_rad'])*1e3 for r in rr],ls,color=COLORS[model],alpha=.85,label=LABEL[model] if case==1 else None)
            if case==1:
                ax[0,2].plot(x,[float(r['tau_model_per_m']) for r in rr],color=COLORS[model],alpha=.85)
                ax[1,0].semilogy(x,np.maximum([float(r['normal_angle_error_rad'])*1e3 for r in rr],1e-7),color=COLORS[model],label=LABEL[model])
                ax[1,1].plot(x,[float(r['transverse_curvature_error_per_m']) for r in rr],color=COLORS[model])
    for key,c in [('w_center_m','#2463A5'),('phi_edge_rad','#B44948'),('normal_angle_rad','#1C987C')]:
        rr=[r for r in convergence if int(r['case'])==1 and r['metric']==key]
        # Normalize each error by its 12x4 magnitude, compare convergence rates.
        vals=np.array([float(r['RMS']) for r in rr]);ax[1,2].loglog([int(r['nx']) for r in rr],vals/vals[0],'o-',color=c,label=key.replace('_',' '))
    ax[0,0].set(title='(a) Centerline displacement',xlabel='s = ℓ/L',ylabel='w (μm)');ax[0,0].legend(frameon=False)
    ax[0,1].set(title='(b) Odd section rotation',xlabel='s = ℓ/L',ylabel='φ (mrad)');ax[0,1].legend(fontsize=10,frameon=False)
    ax[0,2].set(title='(c) Physical twist rate',xlabel='s = ℓ/L',ylabel='τ = L⁻¹ dφ/ds (m⁻¹)')
    ax[1,0].axvline(2/torsion_decay(Geometry(thickness=.3e-6)),color='gray',ls=':');ax[1,0].set(title='(d) Normal error, load 2',xlabel='s = ℓ/L',ylabel='Angle to 72×12 plate (mrad)');ax[1,0].legend(fontsize=10,frameon=False)
    ax[1,1].set(title='(e) Curvature error, load 2',xlabel='s = ℓ/L',ylabel='Δw,yy / L (m⁻¹)')
    ax[1,2].set(title='(f) Mesh convergence',xlabel='Axial elements',ylabel='RMS / RMS at 12×4');ax[1,2].legend(fontsize=10,frameon=False)
    save(fig,'02_boundary_and_mesh')
    # Compression and uncertainty, using physical-case paired bootstrap.
    cm=load('confirmation_metrics.json');bs=load('confirmation_bootstrap.json');selection=load('compression_selection.json')
    methods=['mechanical_refined','low_rank_calibrated','calibrated_refined'];fig,ax=plt.subplots(2,2,figsize=(10,7))
    for a,axis in zip(ax[0],['FN','FT']):
        vals=np.array([cm['confirmation_white_noise'][m][axis+'_RMSE']*1e9 for m in methods]);ci=np.array([bs['confirmation_white_noise'][axis][m] for m in methods])*1e9
        a.bar(range(3),vals,color=[COLORS[m] for m in methods]);a.errorbar(range(3),vals,yerr=[vals-ci[:,0],ci[:,1]-vals],fmt='none',ecolor='black',capsize=4)
        a.set(xticks=range(3),xticklabels=[LABEL[m] for m in methods],ylabel=f'{axis} RMSE (nN)',title=f'({"a" if axis=="FN" else "b"}) New confirmation, white noise')
    trials=selection['thin']['trials']
    ax[1,0].scatter([r['scalars'] for r in trials],[r['tangent_relative_RMS'] for r in trials],c=['#1C987C' if r['linear_selection_passed'] else '#63758A' for r in trials],s=23)
    ax[1,0].axhline(.005,color='black',ls='--',lw=1);ax[1,0].set(yscale='log',xlabel='Stored displacement coefficients',ylabel='Linear tangent relative RMS',title='(c) Frozen linear dimension choice')
    for m in methods:
        rr=[r for r in load('confirmation_results.json') if r['method']==m and r['protocol']=='confirmation_white_noise']
        ax[1,1].plot(range(1,17),[r['mu']-r['true_mu'] for r in rr],'o-',ms=3,color=COLORS[m],label=LABEL[m])
    ax[1,1].axhspan(-.02,.02,color='gray',alpha=.12);ax[1,1].set(xlabel='Distinct physical confirmation condition',ylabel='μ estimate − truth',title='(d) Friction tolerance after inversion');ax[1,1].legend(fontsize=10,frameon=False)
    save(fig,'03_compression_and_confirmation')
    # Real observed regime diagnostics, no interpolated stability boundary.
    truth=load('confirmation_truth.json');specs=load('frozen_design.json')['confirmation_specs'];fig,ax=plt.subplots(1,3,figsize=(10.5,3.7))
    for label,marker in [('thin','o'),('standard','s')]:
        ind=[i for i,r in enumerate(truth) if label in r['id']]
        ax[0].scatter([specs[i]['N']*1e9 for i in ind],[truth[i]['max_slope'] for i in ind],label=label,marker=marker,color='#B44948' if label=='thin' else '#2463A5')
        ax[1].scatter([specs[i]['preload']*1e9 for i in ind],[truth[i]['scaled_Hessian_min_eigenvalue'] for i in ind],marker=marker,color='#B44948' if label=='thin' else '#2463A5')
    ax[0].axhline(.3,ls='--',color='black',lw=1);ax[0].set(xlabel='N (nN)',ylabel='Maximum plate slope',title='(a) Plate slope diagnostic');ax[0].legend(frameon=False)
    ax[1].set(yscale='log',xlabel='Prescribed axial preload (nN)',ylabel='Minimum scaled Hessian eigenvalue',title='(b) Sampled discrete stability')
    env=csv_read(ROOT/'results/stage3/finite_small_spot_sensitivity_envelope.csv')
    ax[2].semilogy([float(r['FN_N'])*1e9 for r in env],np.maximum([float(r['singular_min']) for r in env],1e-16),color='#2463A5')
    sat=[r for r in env if r['saturation']=='True'];onset=float(sat[0]['FN_N'])*1e9
    ax[2].axvspan(onset,1200,color='#D47726',alpha=.15);ax[2].axhline(1e-5,ls=':',color='black');ax[2].set(xlabel='FN (nN), h = 1 μm',ylabel='Smallest scaled sensitivity',title='(c) Detector sensitivity')
    save(fig,'04_regime_and_observability')
    # One-factor and joint negative results.
    factor=load('robustness_factor_metrics.json');robust=load('robustness_results.json');fig,ax=plt.subplots(2,3,figsize=(10.5,7))
    for a,name,label in zip(ax.ravel()[:5],['laser_x','laser_y','thickness','tip_height','detector_roll'],['Laser x ±5 μm','Laser y ±3 μm','Thickness ±5%','Tip height ±10%','Detector roll ±1°']):
        for method in methods:
            rr=[r for r in factor if r['factor']==name and r['method']==method]
            a.plot([r['level'] for r in rr],[r['mu_max_abs'] for r in rr],'o-',ms=3,color=COLORS[method],label=LABEL[method])
        a.axhline(.02,ls='--',color='black',lw=1);a.set(xlabel='Fraction of stated mismatch',ylabel='Max |μ error| over four truths',title=label)
    a=ax[1,2]
    for method in methods:
        rr=[r for r in robust if r['method']==method and r['protocol']=='joint_noiseless' and r['mu'] is not None]
        a.scatter(np.arange(len(rr)),[abs(r['mu']-r['true_mu']) for r in rr],s=15,color=COLORS[method],label=LABEL[method],alpha=.7)
    a.axhline(.02,ls='--',color='black',lw=1);a.set(xlabel='Joint perturbation × fixed truth',ylabel='Absolute μ error (rejections retained)',title='Joint mismatch');ax[0,0].legend(fontsize=10,frameon=False)
    save(fig,'05_fixed_calibration_robustness')
    # Continuous scan; loop decomposition after trace/retrace position registration.
    data=load('scan_results.json');loops=csv_read(RES/'synthetic_scan_loops.csv');measure=load('scan_measurements_with_noise.json');protocol=load('scan_protocol.json')
    fig,ax=plt.subplots(2,2,figsize=(10,7))
    ax[0,0].plot(protocol['positions_um'],protocol['angles_deg'],color='#263238');ax[0,0].set(xlabel='Scan coordinate (μm)',ylabel='Known local slope (deg)',title='(a) Synthetic wedge profile')
    for direction,ls in [(1,'-'),(-1,'--')]:
        for method in ['diagonal','constant_J','low_rank_calibrated','calibrated_refined']:
            rr=sorted([r for r in data if r['method']==method and r['trajectory']==0 and r['direction']==direction],key=lambda r:r['position_um'])
            ax[0,1].plot([r['position_um'] for r in rr],[r['FT_N']*1e9 for r in rr],ls,color=COLORS[method],label=LABEL[method] if direction==1 else None)
    ax[0,1].set(xlabel='Registered scan coordinate (μm)',ylabel='Reconstructed lab FT (nN)',title='(b) Lab lateral force');ax[0,1].legend(fontsize=10,frameon=False)
    for method in ['CP_baseline','mechanical_refined','low_rank_calibrated','calibrated_refined']:
        rr=[r for r in loops if r['method']==method and int(r['trajectory'])==0 and r['status']=='ok']
        ax[1,0].plot([float(r['position_um']) for r in rr],[float(r['friction_halfwidth_N'])*1e9 for r in rr],color=COLORS[method],label=LABEL[method])
        ax[1,1].plot([float(r['position_um']) for r in rr],[float(r['friction_midline_N'])*1e9 for r in rr],color=COLORS[method])
    ax[1,0].axhline(17.5,color='black',ls='--');ax[1,0].set(xlabel='Registered scan coordinate (μm)',ylabel='Friction loop halfwidth (nN)',title='(c) Rotated friction halfwidth');ax[1,0].legend(fontsize=10,frameon=False)
    ax[1,1].axhline(0,color='black',ls='--');ax[1,1].set(xlabel='Registered scan coordinate (μm)',ylabel='Friction loop midline (nN)',title='(d) Rotated friction midline')
    save(fig,'06_synthetic_quasistatic_scan')
    # Optical evidence and contributions, independent current validation in tests.
    rows=csv_read(RES/'zero_load_signal_contributions.csv');fig,ax=plt.subplots(1,3,figsize=(10.5,3.7))
    finite=csv_read(ROOT/'results/stage3/finite_qpd_response.csv')
    ax[0].plot([float(r['centroid_m'])*1e3 for r in finite],[float(r['finite_signal']) for r in finite],label='Finite + gap',color='#2463A5')
    ax[0].plot([float(r['centroid_m'])*1e3 for r in finite],[float(r['ideal_signal']) for r in finite],'--',label='Infinite',color='#D47726');ax[0].legend(frameon=False)
    ax[0].set(xlabel='Detector centroid (mm)',ylabel='Normalized current difference',title='(a) Optical current response')
    for m in methods:
        rr=[r for r in rows if r['geometry']=='thin' and r['method']==m and int(r['channel'])==1]
        ax[1].plot([int(r['load_basis']) for r in rr],[float(r['total']) for r in rr],'o-',label=LABEL[m],color=COLORS[m])
    ax[1].set(xticks=range(4),xticklabels=['p','qQ','qM','t∞'],ylabel='Lateral signal derivative',title='(b) Four input directions');ax[1].legend(fontsize=10,frameon=False)
    rr=[r for r in rows if r['geometry']=='thin' and r['method']=='low_rank_calibrated' and int(r['channel'])==1]
    ax[2].bar(np.arange(4)-.16,[float(r['position']) for r in rr],width=.32,label='Position',color='#D47726')
    ax[2].bar(np.arange(4)+.16,[float(r['normal']) for r in rr],width=.32,label='Normal',color='#1C987C')
    ax[2].set(xticks=range(4),xticklabels=['p','qQ','qM','t∞'],ylabel='Lateral signal derivative',title='(c) Geometric contributions');ax[2].legend(fontsize=10,frameon=False)
    save(fig,'07_optics_and_derivatives')
    # Efficiency only if actual measured distribution exists.
    timing_path=RES/'timing_summary.json'
    if timing_path.exists():
        timing=load('timing_summary.json');fig,ax=plt.subplots(1,2,figsize=(10,4))
        for i,m in enumerate(methods):
            for a,category in zip(ax,['forward_full_Jacobian','cold_initial_inverse']):
                d=timing['distributions'][m+'_'+category]
                a.bar(i,d['median_s']*1e3,color=COLORS[m]);a.vlines(i,d['median_s']*1e3,d['P95_s']*1e3,color='black',lw=1.5)
        for a,title in zip(ax,['(a) Forward + full Jacobian, n=50','(b) Cold initial inverse, n=50']):
            a.set(xticks=range(3),xticklabels=[LABEL[m] for m in methods],ylabel='Measured wall time (ms)',title=title)
        save(fig,'08_computation')
    drift=csv_read(RES/'fixed_beam_drift.csv');fig,ax=plt.subplots(1,3,figsize=(10.5,3.7))
    for method in ['independent_plate',*methods]:
        rr=[r for r in drift if r['method']==method];color='#263238' if method=='independent_plate' else COLORS[method];label='Independent plate' if method=='independent_plate' else LABEL[method]
        for a,key,scale in zip(ax,['dx_m','dy_m','fixed_minus_material_lateral'],[1e6,1e6,1e3]):
            a.plot(range(1,17),[float(r[key])*scale for r in rr],'o-',ms=3,color=color,label=label)
    for a,title,ylabel in zip(ax,['(a) Axial coordinate drift','(b) Transverse coordinate drift','(c) Fixed vs material ray'],['L Δx (μm)','L Δy (μm)','Lateral signal difference (10⁻³)']):
        a.set(xlabel='Physical confirmation condition',ylabel=ylabel,title=title)
    ax[0].legend(frameon=False,fontsize=10);save(fig,'09_fixed_beam_drift')
    print('Stage-four vector figures exported (PNG, SVG, PDF).',flush=True)


if __name__=='__main__':plots()
