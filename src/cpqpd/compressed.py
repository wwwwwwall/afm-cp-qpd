"""Analytic displacement compliance. Offline fitting reads LINEAR sources only.

Online JSON has scalars, not a plate mesh, nodal fields or interpolation table.
Coordinates and displacements are dimensionless using reference L; basis
inputs are reference (p,qQ,qM,t_inf). All derivatives follow the displacement.
"""
from pathlib import Path
from functools import lru_cache
from math import comb
import hashlib
import json
import time
import numpy as np
from numpy.polynomial.chebyshev import chebvander, chebval2d, chebder


class CompressedCompliance:
    def __init__(self,path):
        data=json.loads(Path(path).read_text())
        if data['format']!='analytic_displacement_chebyshev_v1':raise ValueError('Unknown compressed compliance')
        self.metadata=data['metadata'];self.ratio=self.metadata['geometry']['width']/self.metadata['geometry']['length']
        self.coefficients=np.asarray(data['coefficients'],float)
        self.degrees=data['degrees']
        self.derivatives={}
        for dx in range(3):
            for dy in range(3-dx):
                arr=[]
                for j in range(4):
                    arr.append([chebder(chebder(c,m=dx,axis=0),m=dy,axis=1)*2**dx*(2/self.ratio)**dy for c in self.coefficients[j]])
                self.derivatives[dx,dy]=arr

    @lru_cache(maxsize=256)
    def basis_at(self,x,y,dx,dy):
        s=x+.5;out=np.zeros((4,3))
        for j in range(4):
            for k in range(3):
                power=2 if k==2 else 1
                for m in range(min(dx,power)+1):
                    factor=comb(dx,m)*np.prod(np.arange(power-m+1,power+1))*s**(power-m)
                    out[j,k]+=factor*chebval2d(2*s-1,2*y/self.ratio,self.derivatives[dx-m,dy][j][k])
        return out

    def at(self,x,y,z,dx=0,dy=0):
        return np.asarray(z)@self.basis_at(float(x),float(y),dx,dy)


def compress_linear(source,output):
    """Frozen linear-only degree rule in docs/stage4_contract/experiment_plan.md."""
    from .refined import Compliance, RefinedSurface, Refinement
    from .cp_qpd import Geometry
    start=time.perf_counter();source=Path(source);output=Path(output)
    with np.load(source) as data:
        metadata=json.loads(str(data['metadata_json']))
        if metadata.get('calibration')!='zero_preload_linear_plate_only' or metadata['nonlinear_blind_data_used']:
            raise ValueError('Only zero-preload LINEAR calibration sources are allowed')
    reference=Compliance(source);g=Geometry(**metadata['geometry'])
    xs=np.linspace(-.5,.5,81);ys=np.linspace(-g.width/(2*g.length),g.width/(2*g.length),33)
    # Odd/odd knots train; other staggered knots validate. Root is analytic.
    fitx=xs[1::2];fity=ys[::2]
    X,Y=np.meshgrid(fitx,fity,indexing='ij');s=X.ravel()+.5;eta=2*Y.ravel()/(g.width/g.length)
    targets=np.array([[reference.at(x,y,np.eye(4)[j]) for x,y in zip(X.ravel(),Y.ravel())] for j in range(4)])
    valx=xs[2::4];valy=ys[1::4]
    valpoints=[(x,y) for x in valx for y in valy]
    exact={deriv:np.array([[reference.at(x,y,np.eye(4)[j],*deriv) for j in range(4)] for x,y in valpoints]) for deriv in [(0,0),(1,0),(0,1)]}
    # Metric denominator is total linear field, rather than tiny correction.
    base=RefinedSurface(np.zeros(4),g,Refinement(),sensitivity=True)
    total=np.array([base.evaluate(x,y)['dposition'].T/g.length+exact[0,0][i] for i,(x,y) in enumerate(valpoints)])
    denom_position=max(np.sqrt(np.mean(total**2)),1e-10)
    # Analytic reference tangent derivatives from tiny coordinate differences,
    # used OFFLINE only in the selection denominator (not online derivatives).
    totalgrad=[]
    for axis in range(2):
        temp=[];h=1e-6
        for i,(x,y) in enumerate(valpoints):
            delta=[0.,0.];delta[axis]=h
            a=base.evaluate(x+delta[0],y+delta[1])['dposition'].T/g.length
            b=base.evaluate(x-delta[0],y-delta[1])['dposition'].T/g.length
            temp.append((a-b)/(2*h)+exact[(1,0) if axis==0 else (0,1)][i])
        totalgrad.extend(temp)
    denom_grad=max(np.sqrt(np.mean(np.asarray(totalgrad)**2)),1e-10)
    maxpos=max(np.max(abs(total)),1e-10);maxgrad=max(np.max(abs(np.asarray(totalgrad))),1e-10)
    trials=[];candidates=[]
    for nx in [3,5,7,9,12,16,20,24]:
        for ny in [2,4,6]:
            A=(chebvander(2*s-1,nx)[:,:,None]*chebvander(eta,ny)[:,None,:]).reshape(len(s),-1)
            coeff=np.empty((4,3,nx+1,ny+1))
            for k in range(3):
                env=s**(2 if k==2 else 1)
                # Fit the physical displacement, not the divided near-root field.
                sol=np.linalg.lstsq(A*env[:,None],targets[:,:,k].T,rcond=1e-12)[0]
                coeff[:,k]=sol.T.reshape(4,nx+1,ny+1)
            data=dict(format='analytic_displacement_chebyshev_v1',degrees=[nx,ny],metadata=metadata,coefficients=coeff.tolist())
            output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(data,separators=(',',':')))
            model=CompressedCompliance(output)
            err={d:np.array([model.basis_at(x,y,*d) for x,y in valpoints])-truth for d,truth in exact.items()}
            pos_rms=np.sqrt(np.mean(err[0,0]**2))/denom_position
            grad_rms=np.sqrt(np.mean(np.r_[err[1,0],err[0,1]]**2))/denom_grad
            posmax=np.max(abs(err[0,0]))/maxpos;gradmax=max(np.max(abs(err[1,0])),np.max(abs(err[0,1])))/maxgrad
            passed=pos_rms<=.005 and grad_rms<=.005 and posmax<=.02 and gradmax<=.02
            record=dict(degrees=[nx,ny],scalars=int(coeff.size),position_relative_RMS=float(pos_rms),tangent_relative_RMS=float(grad_rms),
                        position_relative_max=float(posmax),tangent_relative_max=float(gradmax),linear_selection_passed=bool(passed))
            trials.append(record);candidates.append((record,data))
    valid=[(r,d) for r,d in candidates if r['linear_selection_passed']]
    record,data=min(valid,key=lambda item:item[0]['scalars']) if valid else min(candidates,key=lambda item:max(item[0]['position_relative_RMS'],item[0]['tangent_relative_RMS']))
    # Keep all coefficients: zero-pruning is optional and not needed for validity.
    data['metadata']={**metadata,'units':dict(coordinates='x=u/L, y=v/L',displacement='R/L per reference dimensionless load',derivatives='with respect to x,y'),
                      'coordinate_extent':dict(x=[-.5,.5],y=[-g.width/(2*g.length),g.width/(2*g.length)]),
                      'input_load_basis':['p','qQ','qM','t_inf'],'reference_force_basis_N':['FN','FL','FT','centroidal_preload'],
                      'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                      'source_file':source.name,'fit_split':'odd axial/even transverse knots, staggered validation',
                      'applicability':'reference geometry, isotropic FvK; nonlinear range established separately, not extrapolation guarantee',
                      'selection':record,'nonlinear_data_read':False}
    output.write_text(json.dumps(data,separators=(',',':'))+'\n')
    return dict(selected=record,trials=trials,elapsed_seconds=time.perf_counter()-start,
                source_bytes=source.stat().st_size,online_bytes=output.stat().st_size,
                calibration_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
