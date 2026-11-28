"""CP centerline with anticlastic transverse shape and geometric normal.

The optional linear compliance residual is calibrated from ZERO-preload linear
plate solves on a separate mesh. Nonlinear blind cases are never used to fit
this model. A calibrated hybrid is explicitly distinguished from analytic CP.
"""
from dataclasses import dataclass
from functools import lru_cache
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RectBivariateSpline
from .cantilever import cantilever_curvature, torsion_decay, gamma_b


def root_profile(s, decay, kind='smooth'):
    """Return twist fraction f,f',f'',f''' and integral from root.

    Smooth choice is (1-exp(-a*s))^4, with a=H4*decay. It retains the old mean
    compliance deficit integral 1/decay while flattening the first three root
    derivatives. Exponential tail is broader; global max is reported, not hidden.
    """
    if kind == 'exponential':
        ex = np.exp(-decay*s)
        return 1-ex, decay*ex, -decay**2*ex, decay**3*ex, s+(ex-1)/decay
    if kind != 'smooth':
        raise ValueError('Unknown root layer')
    # f=(1-e^-a*s)^4. Set a=H_4*decay, so the integral deficit remains 1/decay.
    a = (25/12)*decay
    coeff = np.array([1, -4, 6, -4, 1])
    ex = np.exp(-a*s); q = -np.expm1(-a*s)
    f = q**4
    deriv = [4*a*ex*q**3, 4*a*a*ex*q*q*(4*ex-1),
             4*a**3*ex*q*(1-11*ex+16*ex**2)]
    integ = s+sum(coeff[k]*(1-np.exp(-k*a*s))/(k*a) for k in range(1, 5))
    return f, *deriv, integ


@dataclass(frozen=True)
class Refinement:
    anticlastic: bool = True
    inplane_bending: bool = True
    root_layer: str = 'smooth'
    compliance: str | None = None
    tip_height: float = 10e-6
    shear_torsion_coupling: bool = True
    compliance_policy: str = 'strict'


class Compliance:
    def __init__(self, path):
        data = np.load(path)
        self.metadata = json.loads(str(data['metadata_json']))
        self.x, self.y = data['x'], data['y']
        self.splines = [[RectBivariateSpline(self.x, self.y, data['correction'][j, k], kx=3, ky=3, s=0)
                         for k in range(3)] for j in range(4)]

    def at(self, x, y, z, dx=0, dy=0):
        from math import comb
        out = []
        s = x+.5
        for k in range(3):
            value = 0.
            for j in range(4):
                if k != 2:
                    value += z[j]*self.splines[j][k].ev(x, y, dx=dx, dy=dy)
                else:
                    # Store w/s² so no spline interpolation can relax the clamp.
                    for m in range(min(dx, 2)+1):
                        factor = [s*s, 2*s, 2.][m]
                        value += z[j]*comb(dx, m)*factor*self.splines[j][k].ev(x, y, dx=dx-m, dy=dy)
            out.append(value)
        return np.array(out)


@lru_cache(maxsize=12)
def load_compliance(path):
    if str(path).endswith('.json'):
        from .compressed import CompressedCompliance
        return CompressedCompliance(path)
    return Compliance(path)


class RefinedSurface:
    """A single-valued CP-centered embedding; geometric normal is used in optics.

    The centerline rotation follows the CP curvature, while anticlastic warping
    and side bending are explicit smooth shape corrections. This is an
    approximation with audited equilibrium residuals, not an exact shell.
    Complex-step differentiates the load-dependent dense ODE and shape map;
    no noisy finite differences of ray-traced voltages enter its Jacobian.
    """
    def __init__(self, z, g, refinement=Refinement(), sensitivity=False):
        self.z, self.g, self.refinement = np.asarray(z, float), g, refinement
        if self.z.shape != (4,) or not np.isfinite(self.z).all() or self.z[0] >= np.pi**2/4-1e-8:
            raise ValueError('Four finite loads below first cantilever pole required')
        self.sensitivity = sensitivity
        self.compliance = load_compliance(str(refinement.compliance)) if refinement.compliance else None
        self.correction_transform = np.eye(4)
        if self.compliance:
            expected = self.compliance.metadata['geometry']
            if refinement.compliance_policy == 'strict':
                for key in ['length', 'width', 'thickness', 'young_3d', 'poisson']:
                    if not np.isclose(getattr(g, key), expected[key], rtol=1e-10, atol=0):
                        raise ValueError('Compliance calibration geometry does not match probe')
                if not np.isclose(refinement.tip_height, self.compliance.metadata['tip_height']):
                    raise ValueError('Compliance calibration tip height mismatch')
            elif refinement.compliance_policy == 'frozen_reference':
                # Deployment study: calibration stays fixed PER PHYSICAL FORCE.
                # No test truth or recalibration enters the coordinate transform.
                from .cp_qpd import Geometry
                from .cantilever import load_parameters
                refg=Geometry(**expected);refh=self.compliance.metadata['tip_height']
                for key in ['length','width','mount_deg']:
                    if not np.isclose(getattr(g,key),getattr(refg,key)):
                        raise ValueError('Frozen-reference protocol only supports fixed length/width/mount')
                basis=[(1.,0.,0.,0.),(0.,1.,0.,0.),(0.,0.,1.,0.),(0.,0.,0.,1.)]
                def matrix(geom,height):
                    return np.column_stack([load_parameters(fn,fl,ft,height,geom,pre)['z'] for fn,fl,ft,pre in basis])
                self.correction_transform=matrix(refg,refh)@np.linalg.inv(matrix(g,refinement.tip_height))
            else:
                raise ValueError('Unknown compliance deployment policy')
        self.ode = self._solve(self.z)
        self.perturbed = []
        if sensitivity:
            for j in range(4):
                zz = self.z.astype(complex); zz[j] += 1e-24j
                self.perturbed.append((zz, self._solve(zz)))

    def _solve(self, z):
        p, qq, qm, _ = z
        def rhs(x, state):
            theta = state[0]
            c = cantilever_curvature(x, p, qq, qm)
            return np.array([-c, np.cos(theta), -np.sin(theta)], complex)
        sol = solve_ivp(rhs, (-.5, .5), np.zeros(3, complex), method='DOP853',
                         rtol=3e-13, atol=2e-15, max_step=.02, dense_output=True)
        if not sol.success:
            raise RuntimeError(sol.message)
        tip_z = sol.sol(.5)[2]
        tip_x = sol.sol(.5)[1]
        if self.refinement.shear_torsion_coupling:
            def phi_rhs(x, state):
                f = root_profile(x+.5, torsion_decay(self.g), self.refinement.root_layer)[0]
                theta, rx, rz = sol.sol(x)
                h = self.refinement.tip_height/self.g.length
                lever = (1+(rz-tip_z)/h)*np.cos(theta)-(tip_x-rx)/h*np.sin(theta)
                return np.array([z[3]*f*lever])
            twist_sol = solve_ivp(phi_rhs, (-.5, .5), np.zeros(1, complex), method='DOP853',
                                   rtol=3e-13, atol=2e-15, max_step=.02, dense_output=True)
        else:
            twist_sol = None
        return sol, twist_sol, tip_z, tip_x

    def _raw(self, x, y, z, ode):
        g, cfg = self.g, self.refinement
        p, qq, qm, ti = z
        s, decay = x+.5, torsion_decay(g)
        centerline, twist_solution, tip_z, tip_x = ode
        theta, rx, rz = centerline.sol(x)
        c = cantilever_curvature(x, p, qq, qm)
        # Derivatives c' and c'' of homogeneous beam-column curvature.
        from .cantilever import _cos, _sinc
        cp = (qm*p*_sinc(p, s)+qq*_cos(p, 1-s))/_cos(p, 1.)
        cpp = -p*c
        tf, tfp, tfpp, tfppp, integ = root_profile(s, decay, cfg.root_layer)
        twist, twistp, phi = ti*tf, ti*tfp, ti*integ
        if cfg.shear_torsion_coupling:
            h = cfg.tip_height/g.length
            lever = (1+(rz-tip_z)/h)*np.cos(theta)-(tip_x-rx)/h*np.sin(theta)
            leverp = c*((1+(rz-tip_z)/h)*np.sin(theta)+(tip_x-rx)/h*np.cos(theta))
            twist = ti*tf*lever
            twistp = ti*(tfp*lever+tf*leverp)
            phi = twist_solution.sol(x)[0]
        # Root anticlastic taper has zero value AND first derivative.
        ex = np.exp(-decay*s)
        fb, fbp, fbpp = 1-(1+decay*s)*ex, decay**2*s*ex, decay**2*(1-decay*s)*ex
        a = -g.poisson*fb*c if cfg.anticlastic else 0.
        ap = -g.poisson*(fbp*c+fb*cp) if cfg.anticlastic else 0.
        app = -g.poisson*(fbpp*c+2*fbp*cp+fb*cpp) if cfg.anticlastic else 0.
        # Uniform axial shortening is clamped at s=0, includes thermal preload.
        eps = g.delta*gamma_b(g)*p
        ux, uxp = -eps*s, -eps
        # Side-bending Euler-Bernoulli shape, Ft inferred from t_inf, known H.
        ft = ti*2*(1-g.poisson)*g.bending*g.width*(1-.630*g.thickness/g.width)/(cfg.tip_height*g.length)
        edge_ei = g.young_3d*g.thickness*g.width**3/12
        side = ft*g.length**2/edge_ei if cfg.inplane_bending else 0.
        v = side*s*s*(3-s)/6
        vp, vpp = side*s*(2-s)/2, side*(1-s)
        # In-plane plane section u=-y v', with its clamp satisfied exactly.
        r = np.array([rx+ux-y*vp, y+v, rz+phi*y+.5*a*y*y])
        tx = np.array([np.cos(theta)+uxp-y*vpp, vp,
                       -np.sin(theta)+twist*y+.5*ap*y*y])
        ty = np.array([-vp, 1., phi+a*y])
        txx = np.array([np.sin(theta)*c+y*side, vpp,
                        np.cos(theta)*c+twistp*y+.5*app*y*y])
        txy = np.array([-vpp, 0., twist+ap*y])
        tyy = np.array([0., 0., a])
        if self.compliance:
            reference_z = self.correction_transform@z
            r += self.compliance.at(x, y, reference_z)
            tx += self.compliance.at(x, y, reference_z, dx=1)
            ty += self.compliance.at(x, y, reference_z, dy=1)
            txx += self.compliance.at(x, y, reference_z, dx=2)
            txy += self.compliance.at(x, y, reference_z, dx=1, dy=1)
            tyy += self.compliance.at(x, y, reference_z, dy=2)
        cross = np.cross(tx, ty); norm = np.sqrt(cross@cross); n = cross/norm
        nx_raw = np.cross(txx, ty)+np.cross(tx, txy)
        ny_raw = np.cross(txy, ty)+np.cross(tx, tyy)
        proj = (np.eye(3)-np.outer(n, n))/norm
        dnxy = proj@np.column_stack([nx_raw, ny_raw])
        return dict(r=r, tangents=np.column_stack([tx, ty]), normal=n,
                    nxy=dnxy, hessian=np.array([txx, txy, tyy]))

    def evaluate(self, x, y, path='uv'):
        if path != 'uv':
            raise ValueError('Refined surface has an explicit embedding; use compatibility audit for CP paths')
        if not -.5-1e-14 <= x <= .5+1e-14 or abs(y) > self.g.width/(2*self.g.length)+1e-14:
            raise ValueError('Beam point outside the physical probe')
        raw = self._raw(x, y, self.z, self.ode)
        out = dict(position=self.g.length*raw['r'].real, normal=raw['normal'].real,
                   surface_tangents=raw['tangents'].real,
                   position_coordinate_derivatives=self.g.length*raw['tangents'].real,
                   normal_coordinate_derivatives=raw['nxy'].real,
                   embedding_geometric_normal=raw['normal'].real, transport_embedding_normal_angle=0.,
                   model='calibrated_CP_hybrid' if self.compliance else 'anticlastic_CP_embedding')
        if self.sensitivity:
            dr, dn = [], []
            for zz, ode in self.perturbed:
                pert = self._raw(x, y, zz, ode)
                dr.append(pert['r'].imag/1e-24)
                dn.append(pert['normal'].imag/1e-24)
            out['dposition'] = self.g.length*np.array(dr).T
            out['dnormal'] = np.array(dn).T
        return out


def calibrate_compliance(path, g, tip_height=10e-6, nx=12, ny=4):
    """Four ZERO-preload linear responses; no nonlinear blind data are read.

    Corrects linear displacement residual against the analytic anticlastic
    embedding. Mesh and load provenance are persisted and checked on use.
    """
    from .plate_benchmark import PlateBenchmark
    from .cantilever import load_parameters
    from pathlib import Path
    p = PlateBenchmark(g, nx, ny)
    amplitude = 1e-10
    loads = [(amplitude, 0, 0, 0), (0, amplitude, 0, 0),
             (0, 0, amplitude, 0), (0, 0, 0, amplitude)]
    states, zs = [], []
    for fn, fl, ft, thermal in loads:
        states.append(p.solve(fn, fl=fl, ft=ft, thermal_preload=thermal, nonlinear=False, tip_height=tip_height))
        zs.append(load_parameters(fn, fl, ft, tip_height, g, thermal)['z'])
    inverse = np.linalg.inv(np.array(zs))
    xs, ys = np.linspace(-.5, .5, 81), np.linspace(-g.width/(2*g.length), g.width/(2*g.length), 33)
    exact = np.empty((4, 3, len(xs), len(ys)))
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            responses = np.array([s.evaluate(x, y)['position']/g.length-np.array([x+.5, y, 0.]) for s in states])
            exact[:, :, i, j] = inverse@responses
    # Compute the analytic zero-load linearization using the complex-step
    # shape-map sensitivities. No blind response enters this calculation.
    correction = exact.copy()
    cfg = Refinement(tip_height=tip_height)
    base = RefinedSurface(np.zeros(4), g, cfg, sensitivity=True)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            dz = base.evaluate(x, y)['dposition'].T/g.length
            correction[:, :, i, j] -= dz
    # Clamp enforcement is inherited from both physical and analytic fields.
    correction[:, :, 0, :] = 0.
    correction[:, 2, 1:, :] /= (xs[1:]+.5)[None, :, None]**2
    correction[:, 2, 0, :] = 2*correction[:, 2, 1, :]-correction[:, 2, 2, :]
    metadata = dict(geometry=g.__dict__, tip_height=tip_height, mesh=[nx, ny],
                    calibration='zero_preload_linear_plate_only', force_amplitude_N=amplitude,
                    nonlinear_blind_data_used=False, parameters='p,qQ,qM,t_inf',
                    baseline=cfg.__dict__, linear_solve_logs=[s.log for s in states])
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=xs, y=ys, correction=correction, metadata_json=json.dumps(metadata),
                        linear_plate_coefficients=np.array([s.coefficients for s in states]), calibration_z=np.array(zs))
    load_compliance.cache_clear()
    return metadata
