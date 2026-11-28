"""Independent full-plate field recovery and root-resolution study."""
from pathlib import Path
import json
import numpy as np
from cpqpd.cp_qpd import Geometry,Optics,cantilever_loads,optical_readout
from cpqpd.cantilever import torsion_decay,gamma_b,cantilever_curvature
from cpqpd.refined import Refinement,RefinedSurface,root_profile
from cpqpd.plate_benchmark import PlateBenchmark
from stage4_support import ROOT,RES,save_state,restore,config_ref,csv_write,write_json,sha


def field_at(sol,s):
    """s=ell/L; phi radians, tau=(1/L)dphi/ds in m^-1."""
    g=sol.plate.g;b=g.width/g.length;ys=np.linspace(-b/2,b/2,21)
    vals=[sol.evaluate(s-.5,y) for y in ys]
    w=np.array([v['position'][2]/g.length for v in vals]);wx=np.array([v['slopes'][0] for v in vals])
    phi=(w[-1]-w[0])/b;phi_fit=np.polyfit(ys,w,2)[1]
    tau=(wx[-1]-wx[0])/b/g.length
    odd=(w-w[::-1])/2;even=(w+w[::-1])/2
    center=vals[len(ys)//2];op=sol.plate.point_operators(s-.5,0)
    return dict(s=s,w_center_m=center['position'][2],normal_x=center['normal'][0],normal_y=center['normal'][1],normal_z=center['normal'][2],
                phi_edge_rad=phi,phi_section_fit_rad=phi_fit,phi_geometric_rad=float(np.arctan2(-center['normal'][1],center['normal'][2])),
                twist_rate_per_m=tau,centerline_transverse_curvature_per_m=float(op['wyy']@sol.coefficients/g.length),
                odd_w_RMS_m=float(np.sqrt(np.mean(odd**2))*g.length),even_w_RMS_m=float(np.sqrt(np.mean(even**2))*g.length))


def reduced_field(surface,s,g):
    b=g.width/g.length;ys=np.linspace(-b/2,b/2,21);vals=[surface.evaluate(s-.5,y) for y in ys]
    w=np.array([v['position'][2]/g.length for v in vals]);slopes=np.array([v['surface_tangents'][2,0] for v in vals])
    center=vals[10];raw=surface._raw(s-.5,0,surface.z,surface.ode)
    return dict(w_center_m=center['position'][2],normal=center['normal'],phi_edge_rad=(w[-1]-w[0])/b,
                phi_section_fit_rad=np.polyfit(ys,w,2)[1],twist_rate_per_m=(slopes[-1]-slopes[0])/b/g.length,
                centerline_transverse_curvature_per_m=float(raw['hessian'][2,2].real/g.length))


def boundary():
    g=Geometry(thickness=.3e-6);op=Optics();ss=np.unique(np.r_[np.linspace(0,.15,121),np.linspace(.15,1,171)])
    allfields=[];modelrows=[];convergence=[];ranges=[];signals=[];source=[];cache={}
    loads=[(60e-9,20e-9,0.),(100e-9,-40e-9,150e-9)]
    for case,(fn,ft,pre) in enumerate(loads):
        fields={};solutions={}
        for nx,ny in [(12,4),(24,8),(48,8),(72,12)]:
            path=RES/'states'/f'boundary_{case}_{nx}x{ny}.npz'
            if path.exists():sol=restore(path,cache)
            else:
                key=(g.thickness,nx,ny)
                if key not in cache:cache[key]=PlateBenchmark(g,nx,ny)
                sol=cache[key].solve(fn,ft=ft,thermal_preload=pre);save_state(path,sol)
            samples=[field_at(sol,float(s)) for s in ss];fields[nx]=samples;solutions[nx]=sol
            allfields.extend(dict(case=case,nx=nx,ny=ny,root_dx_um=g.length/nx*1e6,**row) for row in samples)
            source.append(dict(file=str(path.relative_to(ROOT)),sha256=sha(path),case=case,nx=nx,ny=ny,
                               final_equilibrium_residual=sol.log[-1]['relative_residual']))
            print(f'Boundary case {case}, mesh {nx}x{ny}: fields recovered.',flush=True)
        finest=fields[72]
        for nx in [12,24,48]:
            rr=fields[nx]
            for key in ['w_center_m','phi_edge_rad','twist_rate_per_m','centerline_transverse_curvature_per_m']:
                errors=np.array([a[key]-b[key] for a,b in zip(rr,finest)])
                convergence.append(dict(case=case,nx=nx,metric=key,max_abs=float(np.max(abs(errors))),RMS=float(np.sqrt(np.mean(errors**2))),
                    root_max_abs=float(np.max(abs(errors[ss<=2/torsion_decay(g)]))),working_max_abs=float(np.max(abs(errors[(ss>=.6)&(ss<=.95)])))))
            angles=[]
            for a,b in zip(rr,finest):
                na=np.array([a['normal_x'],a['normal_y'],a['normal_z']]);nb=np.array([b['normal_x'],b['normal_y'],b['normal_z']])
                angles.append(np.arctan2(np.linalg.norm(np.cross(na,nb)),na@nb))
            convergence.append(dict(case=case,nx=nx,metric='normal_angle_rad',max_abs=float(max(angles)),RMS=float(np.sqrt(np.mean(np.array(angles)**2))),
                root_max_abs=float(np.max(np.array(angles)[ss<=2/torsion_decay(g)])),working_max_abs=float(np.max(np.array(angles)[(ss>=.6)&(ss<=.95)]))))
        z=cantilever_loads(fn,0,ft,1e-5,g,pre)['z']
        cfgs=dict(exponential=Refinement(root_layer='exponential'),quartic=Refinement(root_layer='smooth'),
                  mechanical_refined=Refinement(),low_rank_calibrated=config_ref('low_rank_calibrated',g),calibrated_refined=config_ref('calibrated_refined',g))
        for name,cfg in cfgs.items():
            surface=RefinedSurface(z,g,cfg);errors=[]
            for i,s in enumerate(ss):
                rr=reduced_field(surface,float(s),g);f=finest[i];n=np.array([f['normal_x'],f['normal_y'],f['normal_z']]);angle=float(np.arctan2(np.linalg.norm(np.cross(rr['normal'],n)),rr['normal']@n))
                kind='exponential' if name=='exponential' else 'smooth';fl,fp,_,third,_=root_profile(s,torsion_decay(g),kind)
                fb=1-(1+torsion_decay(g)*s)*np.exp(-torsion_decay(g)*s);c=cantilever_curvature(s-.5,*z[:3]).real
                proxy=gamma_b(g)*(z[0]*(fb-1)*c+(z[3]*third+z[0]*fb*z[3]*fp)*.08)
                # The inherited residual proxy is affine in transverse y.
                # Its exact max absolute value over the FULL physical width
                # is |A|+|B| W/(2L), not its value at the old y=.08 section.
                width_peak=gamma_b(g)*(abs(z[0]*(fb-1)*c)+abs(z[3]*third+z[0]*fb*z[3]*fp)*g.width/(2*g.length))
                record=dict(case=case,model=name,s=s,displacement_error_m=rr['w_center_m']-f['w_center_m'],normal_angle_error_rad=angle,
                            phi_error_rad=rr['phi_edge_rad']-f['phi_edge_rad'],twist_rate_error_per_m=rr['twist_rate_per_m']-f['twist_rate_per_m'],
                            phi_model_rad=rr['phi_edge_rad'],tau_model_per_m=rr['twist_rate_per_m'],
                            transverse_curvature_error_per_m=rr['centerline_transverse_curvature_per_m']-f['centerline_transverse_curvature_per_m'],
                            root_balance_proxy=proxy,proxy_reference_y=.08,root_balance_full_width_abs_peak=width_peak)
                modelrows.append(record);errors.append(record)
            # A suffix tolerances study. Tip singularity may prevent any suffix.
            good=np.array([abs(r['displacement_error_m'])<1e-7 and r['normal_angle_error_rad']<1e-3 and abs(r['phi_error_rad'])<1e-4 for r in errors])
            suffix=np.logical_and.accumulate(good[::-1])[::-1];valid=ss[suffix]
            # Also find contiguous usable intervals without assuming a suffix.
            intervals=[];begin=None
            for i,ok in enumerate(good):
                if ok and begin is None:begin=i
                if begin is not None and (not ok or i==len(ss)-1):
                    end=i if ok else i-1;intervals.append([float(ss[begin]),float(ss[end])]);begin=None
            ranges.append(dict(case=case,model=name,candidate_partition_s=2/torsion_decay(g),
                               suffix_start_s=float(valid[0]) if len(valid) else None,empirical_usable_intervals_s=intervals,
                               global_proxy_peak=max(r['root_balance_full_width_abs_peak'] for r in errors),
                               reference_section_proxy_peak=max(abs(r['root_balance_proxy']) for r in errors),
                               note='Reference72x12 remains discrete; convergence diagnostics separate'))
            for x in np.linspace(.1,.45,8):
                try:
                    state=surface.evaluate(x,.04)
                    from cpqpd.cantilever import intersect_fixed_beam
                    pred=optical_readout(intersect_fixed_beam(surface,x,.04,g),x,.04,g,op)
                    obs=solutions[72].optical_signal(x=x,y=.04,optics=op)
                    signals.append(dict(case=case,model=name,x=x,vertical_error=pred['signal'][0]-obs['signal'][0],lateral_error=pred['signal'][1]-obs['signal'][1],status='ok'))
                except (ValueError,RuntimeError) as exc:signals.append(dict(case=case,model=name,x=x,status='failed',message=str(exc)))
    csv_write(RES/'boundary_plate_fields.csv',allfields);csv_write(RES/'boundary_model_errors.csv',modelrows)
    csv_write(RES/'boundary_mesh_convergence.csv',convergence);csv_write(RES/'boundary_laser_signal_errors.csv',signals)
    write_json(RES/'boundary_working_ranges.json',ranges);write_json(RES/'boundary_sources.json',source)
    write_json(RES/'boundary_definition.json',dict(s='ell/L, from clamp',phi='(w_plus-w_minus)/W physical displacements, radians',
        tau='(wx_plus-wx_minus)/(W/L)/L [m^-1]',crosscheck='quadratic full-section fit, coefficient of y; geometric-normal atan(-ny/nz)',
        anticlastic='even-in-y part separated from odd twist',high_derivatives='Curvature and twist rate are evaluated from BFS derivatives; no claim about converged third derivatives',
        selection_tolerances=dict(displacement_m=1e-7,normal_angle_rad=.001,section_angle_rad=.0001),mesh='uniform axial refinement resolves root increasingly; no local mesh equivalence assumed'))
