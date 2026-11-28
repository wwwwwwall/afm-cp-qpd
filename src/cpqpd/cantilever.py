"""Clamped CP reduction, exact derivatives of its path-defined embedding.

z=(p,q_Q,q_M,t_inf). This reduction is audited against an independent plate;
the supplied stiffness interpolation and exponential root layer are hypotheses.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm, expm_frechet


def gamma_b(g):
    a = np.pi*g.length/g.width
    return 1-g.poisson**2+g.poisson**2*np.tanh(a)/a


def torsion_decay(g):
    return np.sqrt(24*(1-g.poisson)/(1-.630*g.thickness/g.width))*g.length/g.width


def load_parameters(fn, fl, ft, height, g, thermal_preload=0., moment_convention='cross_product'):
    if height <= 0:
        raise ValueError('Positive tip height required')
    if g.thickness/g.width >= .3:
        raise ValueError('Thin rectangular section required for torsion approximation')
    a = np.deg2rad(g.mount_deg)
    p_contact = fn*np.sin(a)+fl*np.cos(a)
    p_total = p_contact+thermal_preload
    shear = fn*np.cos(a)-fl*np.sin(a)
    # Single right-handed convention: (0,0,-H) x (-P,FT,-Q)=(HFT,HP,0).
    if moment_convention != 'cross_product':
        raise ValueError('Only right-handed cross_product moments are supported; see stage-3 migration')
    moment, torque = height*p_contact, height*ft
    d = gamma_b(g)*g.bending*g.width
    ps, ms = g.length**2/d, g.length/d
    ts = height*g.length/(2*(1-g.poisson)*g.bending*g.width*(1-.630*g.thickness/g.width))
    z = np.array([p_total*ps, shear*ps, moment*ms, ts*ft])
    dz = np.array([[np.sin(a)*ps, np.cos(a)*ps, 0.],
                   [np.cos(a)*ps, -np.sin(a)*ps, 0.],
                   [height*np.sin(a)*ms, height*np.cos(a)*ms, 0.],
                   [0., 0., ts]])
    shear_source_bound = 2*abs(ft/g.width)*abs(z[3])/g.length
    return dict(z=z, P=p_total, P_contact=p_contact, Q_perp=shear,
                M_tip_v=moment, T_tip=torque, Sigma=ft/g.width,
                thermal_preload=thermal_preload, gamma_B=gamma_b(g),
                D_eff=d, lambda_T_L=torsion_decay(g), dz_dforces=dz,
                shear_twist_source_bound_N_per_m2=shear_source_bound,
                shear_twist_source_bound_dimensionless=shear_source_bound*g.length**3/g.bending,
                moment_convention=moment_convention)


def _cos(p, s):
    if abs(p) < 1e-6:
        from math import factorial
        return sum((-p)**j*s**(2*j)/factorial(2*j) for j in range(6))
    return np.cos(np.sqrt(p+0j)*s)


def _sinc(p, s):
    if abs(p) < 1e-6:
        from math import factorial
        return sum((-p)**j*s**(2*j+1)/factorial(2*j+1) for j in range(6))
    k = np.sqrt(p+0j)
    return np.sin(k*s)/k


def cantilever_curvature(x, p, qq, qm):
    s = x+.5
    return -(qm*_cos(p, s)+qq*_sinc(p, 1-s))/_cos(p, 1.)


def fundamental_forms(x, y, z, g, mode='cantilever_cp', eq_x=.4):
    from .cp_qpd import _strip_forms
    if mode == 'strip_a3':
        a, ax, b = _strip_forms(x, z, g)
        return a, ax, b, np.diag([-2*g.poisson*z[2]**2, 2*z[2]**2])
    p, qq, qm, ti = z
    s, lam = x+.5, torsion_decay(g)
    ex = np.exp(-lam*s)
    twist = ti*(1-ex)
    twist_prime = ti*lam*ex
    phi = ti*(s+(ex-1)/lam)
    # Smooth root strain restraint: g(root)=1 and g'(root)=0.
    f = 1-(1+lam*s)*ex
    fp, fpp = lam**2*s*ex, lam**2*(1-lam*s)*ex
    d, nu = g.delta*gamma_b(g), g.poisson
    a = np.diag([1-2*d*p*f-nu*phi**2, 1+2*nu*d*p*f+phi**2]).astype(complex)
    ax = np.diag([-2*d*p*fp-2*nu*phi*twist,
                   2*nu*d*p*fp+2*phi*twist]).astype(complex)
    axx = np.diag([-2*d*p*fpp-2*nu*(twist**2+phi*twist_prime),
                    2*nu*d*p*fpp+2*(twist**2+phi*twist_prime)]).astype(complex)
    if mode == 'cantilever_cp':
        c = cantilever_curvature(x, p, qq, qm)
    elif mode == 'cantilever_eq':
        qe = (3-2*eq_x)*qq/4+qm
        c = -qe*_cos(p, x)/_cos(p, .5)
    else:
        raise ValueError('Unknown boundary mode')
    # b_uu includes phi'' y, required by linear Codazzi for nonuniform twist.
    b = np.array([[c+twist_prime*y, twist], [twist, 0.]], dtype=complex)
    return a, ax, b, axx


def coefficients(x, y, z, axis, g, mode, eq_x=.4):
    a, ax, b, _ = fundamental_forms(x, y, z, g, mode, eq_x)
    e, gg, ep, gp = a[0, 0], a[1, 1], ax[0, 0], ax[1, 1]
    c = np.zeros((3, 3), dtype=complex)
    if axis == 0:
        c[0, 0], c[1, 1] = ep/(2*e), gp/(2*gg)
    else:
        c[0, 1], c[1, 0] = -gp/(2*e), gp/(2*gg)
    c[2, :2] = b[axis]
    c[:2, 2] = -b[:, axis]/np.array([e, gg])
    return c


def homogeneous_coefficient(x, y, z, axis, g, mode, eq_x):
    c = np.zeros((4, 4), dtype=complex)
    c[:3, :3] = coefficients(x, y, z, axis, g, mode, eq_x)
    c[axis, 3] = 1.
    return c


class CPTransport:
    """One dense longitudinal solve, analytic transverse matrix exponential.

    Coordinate derivatives differentiate the ACTUAL uv embedding. Because the
    approximate fundamental forms have Omega!=0, using F Cx as its x derivative
    away from y=0 would not be mathematically consistent (tracked explicitly).
    """
    def __init__(self, z, g, mode='cantilever_cp', eq_x=.4, sensitivity=False):
        self.z, self.g, self.mode, self.eq_x = np.asarray(z, float), g, mode, eq_x
        self.sensitivity = sensitivity
        nz = 3 if mode == 'strip_a3' else 4
        if self.z.shape != (nz,) or not np.all(np.isfinite(self.z)):
            raise ValueError(f'{mode} expects {nz} finite load parameters')
        pole = np.pi**2 if mode == 'strip_a3' else np.pi**2/4
        if self.z[0] >= pole-1e-8:
            raise ValueError('Compression reaches the first branch pole')
        if mode not in ['strip_a3', 'cantilever_eq', 'cantilever_cp']:
            raise ValueError('Unknown boundary mode')
        for x in np.linspace(-.5, .5, 33):
            if np.min(np.diag(fundamental_forms(x, 0, self.z, g, mode, eq_x)[0]).real) <= 0:
                raise ValueError('Nonpositive metric')
        self.nz = nz
        self.h0 = self._seed(self.z).real
        initial = self.h0.ravel()
        if sensitivity:
            dseed = []
            for j in range(nz):
                zz = self.z.astype(complex); zz[j] += 1e-25j
                dseed.append((self._seed(zz).imag/1e-25).ravel())
            initial = np.r_[initial, np.array(dseed).ravel()]

        def rhs(x, state):
            h = state[:16].reshape(4, 4)
            c = homogeneous_coefficient(x, 0., self.z, 0, g, mode, eq_x).real
            out = [(h@c).ravel()]
            if sensitivity:
                ds = state[16:].reshape(nz, 4, 4)
                for j in range(nz):
                    zz = self.z.astype(complex); zz[j] += 1e-25j
                    dc = homogeneous_coefficient(x, 0., zz, 0, g, mode, eq_x).imag/1e-25
                    out.append((ds[j]@c+h@dc).ravel())
            return np.concatenate(out)

        self.solution = solve_ivp(rhs, (-.5, .5), initial, method='DOP853',
                                  rtol=2e-13, atol=2e-15, dense_output=True,
                                  max_step=.04)
        if not self.solution.success:
            raise RuntimeError(self.solution.message)

    def _seed(self, z):
        a = fundamental_forms(-.5, 0, z, self.g, self.mode, self.eq_x)[0]
        return np.diag([np.sqrt(a[0, 0]), np.sqrt(a[1, 1]), 1., 1.]).astype(complex)

    def evaluate(self, x, y, path='uv'):
        if not -.5-1e-14 <= x <= .5+1e-14 or abs(y) > self.g.width/(2*self.g.length)+1e-14:
            raise ValueError('Beam spot lies outside the cantilever')
        x = float(np.clip(x, -.5, .5))
        if path == 'vu':
            return self._evaluate_vu(x, y)
        if path != 'uv':
            raise ValueError('Unknown path')
        z, g, mode, eq_x = self.z, self.g, self.mode, self.eq_x
        longitudinal = self.solution.sol(x)
        hx = longitudinal[:16].reshape(4, 4)
        cy = homogeneous_coefficient(x, 0., z, 1, g, mode, eq_x).real
        ey = expm(y*cy)
        h = hx@ey
        cx0 = homogeneous_coefficient(x, 0., z, 0, g, mode, eq_x).real
        cyprime = homogeneous_coefficient(x+1e-25j, 0., z, 1, g, mode, eq_x).imag/1e-25
        hxder = hx@cx0@ey+hx@expm_frechet(y*cy, y*cyprime, compute_expm=False)
        hyder = h@cy
        derivatives = np.array([hxder, hyder])
        out = self._state(h, x, y)
        out['surface_tangents'] = derivatives[:, :3, 3].T
        nr = h[:3, 2]; norm = np.linalg.norm(nr)
        proj = (np.eye(3)-np.outer(out['normal'], out['normal']))/norm
        out['normal_coordinate_derivatives'] = proj@derivatives[:, :3, 2].T
        out['position_coordinate_derivatives'] = g.length*out['surface_tangents']
        transported = h@homogeneous_coefficient(x, y, z, 0, g, mode, eq_x).real
        out['coordinate_connection_defect'] = float(np.linalg.norm(hxder-transported))
        geom_n = np.cross(out['surface_tangents'][:, 0], out['surface_tangents'][:, 1])
        geom_n /= np.linalg.norm(geom_n)
        out['embedding_geometric_normal'] = geom_n
        out['transport_embedding_normal_angle'] = float(np.arctan2(
            np.linalg.norm(np.cross(out['normal'], geom_n)), np.dot(out['normal'], geom_n)))
        if self.sensitivity:
            dh = np.empty((self.nz, 4, 4))
            dl = longitudinal[16:].reshape(self.nz, 4, 4)
            for j in range(self.nz):
                zz = z.astype(complex); zz[j] += 1e-25j
                dcy = homogeneous_coefficient(x, 0., zz, 1, g, mode, eq_x).imag/1e-25
                dh[j] = dl[j]@ey+hx@expm_frechet(y*cy, y*dcy, compute_expm=False)
            out['dposition'] = g.length*dh[:, :3, 3].T
            out['dnormal'] = proj@dh[:, :3, 2].T
        return out

    def _state(self, h, x, y):
        f = h[:3, :3]
        a = fundamental_forms(x, y, self.z, self.g, self.mode, self.eq_x)[0].real
        metric = np.zeros((3, 3)); metric[:2, :2] = a; metric[2, 2] = 1.
        n = f[:, 2]/np.linalg.norm(f[:, 2])
        # The transported normal need not equal the normal of the path embedding.
        return dict(frame=f, normal=n, position=self.g.length*h[:3, 3],
                    metric_error=float(np.max(abs(f.T@f-metric))))

    def _evaluate_vu(self, x, y):
        cy = homogeneous_coefficient(-.5, 0., self.z, 1, self.g, self.mode, self.eq_x).real
        seed = self.h0@expm(y*cy)
        def rhs(xx, hh):
            c = homogeneous_coefficient(xx, y, self.z, 0, self.g, self.mode, self.eq_x).real
            return (hh.reshape(4, 4)@c).ravel()
        if x == -.5:
            h = seed
        else:
            sol = solve_ivp(rhs, (-.5, x), seed.ravel(), method='DOP853',
                            rtol=2e-13, atol=2e-15, max_step=.04)
            h = sol.y[:, -1].reshape(4, 4)
        return self._state(h, x, y)


def intersect_fixed_beam(surface, x0, y0, g, sensitivity=False):
    target = g.rotation@np.array([x0+.5, y0, 0.])
    xi = np.array([x0, y0], dtype=float)
    for iteration in range(24):
        state = surface.evaluate(*xi)
        residual = (g.rotation@(state['position']/g.length)-target)[:2]
        if np.linalg.norm(residual) < 3e-15:
            break
        m = (g.rotation@state['surface_tangents'])[:2]
        if np.linalg.cond(m) > 1e10:
            raise ValueError('Grazing or folded beam intersection')
        step = np.linalg.solve(m, residual)
        accepted = False
        for k in range(12):
            candidate = xi-step*.5**k
            try:
                trial = surface.evaluate(*candidate)
                rr = (g.rotation@(trial['position']/g.length)-target)[:2]
            except ValueError:
                continue
            if np.linalg.norm(rr) < np.linalg.norm(residual):
                xi, accepted = candidate, True
                break
        if not accepted:
            raise ValueError('Fixed incident beam leaves the surface or Newton fails')
    else:
        raise RuntimeError('Fixed beam Newton intersection did not converge')
    m = (g.rotation@state['surface_tangents'])[:2]
    if sensitivity:
        drift_j = -np.linalg.solve(m, (g.rotation@(state['dposition']/g.length))[:2])
        state['partial_dnormal'] = state['dnormal'].copy()
        state['dnormal'] += state['normal_coordinate_derivatives']@drift_j
        state['dposition'] += state['position_coordinate_derivatives']@drift_j
        state['spot_jacobian'] = drift_j
    state.update(spot_coordinates=xi, spot_drift=xi-np.array([x0, y0]),
                 intersection_residual=float(np.linalg.norm(residual)),
                 intersection_iterations=iteration+1,
                 intersection_condition=float(np.linalg.cond(m)))
    return state


def residuals(x, y, z, g, mode='cantilever_cp'):
    a, ax, b, axx = (v.real for v in fundamental_forms(x, y, z, g, mode))
    e, gg, ep, gp = a[0, 0], a[1, 1], ax[0, 0], ax[1, 1]
    ka = -axx[1, 1]/(2*e*gg)+gp*(ep*gg+e*gp)/(4*(e*gg)**2)
    kb = np.linalg.det(b)/np.linalg.det(a)
    cu, cv = (coefficients(x, y, z, i, g, mode).real for i in [0, 1])
    dxv = coefficients(x+1e-25j, y, z, 1, g, mode).imag/1e-25
    dyu = coefficients(x, y+1e-25j, z, 0, g, mode).imag/1e-25
    omega = dxv-dyu+cu@cv-cv@cu
    return dict(gauss=float(ka-kb), connection_curvature_norm=float(np.linalg.norm(omega)),
                max_stretch_strain=float(np.max(abs((a-np.eye(2))/2))),
                h_max_curvature=float(g.thickness/g.length*np.max(abs(np.linalg.eigvals(np.linalg.solve(a, b))))))


def root_layer_balance_residual(x, y, mapped, g):
    """Effective bending balance audit, including root-layer higher derivatives.

    Returns dimensionaless residual divided by B/L³; this is a diagnostic of
    the reduction, not an assertion that a modified CP PDE has been solved.
    """
    p, qq, qm, ti = mapped['z']
    lam, s = torsion_decay(g), x+.5
    ex = np.exp(-lam*s)
    twist, tp, tppp = ti*(1-ex), ti*lam*ex, ti*lam**3*ex
    f = 1-(1+lam*s)*ex
    c = cantilever_curvature(x, p, qq, qm).real
    root_term = gamma_b(g)*(p*(f-1)*c+(tppp+p*f*tp)*y)
    shear_term = 2*mapped['Sigma']*g.length**2/g.bending*twist
    return dict(root_layer_balance_residual=float(root_term),
                shear_twist_balance_source=float(shear_term),
                total_balance_residual=float(root_term+shear_term))


def wedge_loads(normal_reaction, mu, angle_deg, direction):
    """Lateral y-z wedge, positive mu and signed scan direction +/-1.

    f_lab=N[(0,-sin(theta),-cos(theta))-s*mu*(0,cos(theta),-sin(theta))].
    N is surface-normal reaction; FN is the lab vertical force magnitude.
    """
    if direction not in [-1, 1] or normal_reaction < 0 or mu < 0:
        raise ValueError('N,mu>=0 and scan direction +/-1 required')
    th = np.deg2rad(angle_deg)
    fn = normal_reaction*(np.cos(th)-direction*mu*np.sin(th))
    ft = -normal_reaction*(np.sin(th)+direction*mu*np.cos(th))
    return dict(fn=fn, fl=0., ft=ft, friction=direction*mu*normal_reaction,
                normal_reaction=normal_reaction, mu=mu, direction=direction)


def constrained_inverse(signal, g, optics, x=.4, y=.04, tip_height=10e-6,
                        thermal_preload=0., constraint='known_fl', known=0.,
                        wedge_angle_deg=15., direction=1, initial=(1., .1),
                        force_scale=1e-7, sigma=1e-5,
                        boundary_mode='cantilever_cp', ray_mode='space_fixed',
                        moment_convention='cross_product', refinement=None):
    """Two-parameter constrained load inverse, forces scaled by force_scale.

    known_fl: unknown FN,FT (FL supplied).
    known_fn: unknown FL,FT (normal feedback set point supplied).
    axial: unknown FN,FT and FL derived from known total axial resultant.
    wedge: unknown N,mu; wedge geometry and direction supplied.
    Fitted unknowns and covariance are in these declared scaled coordinates.
    """
    from scipy.optimize import least_squares
    from .cp_qpd import force_forward
    signal = np.asarray(signal, float)
    noise = np.broadcast_to(np.asarray(sigma, float), (2,))
    if signal.shape != (2,) or not np.all(np.isfinite(signal)) or np.any(noise <= 0):
        raise ValueError('Two finite signals and positive sigma required')
    aa = np.deg2rad(g.mount_deg)

    def decode(v):
        if constraint == 'known_fl':
            f = np.array([v[0]*force_scale, known, v[1]*force_scale])
            d = np.array([[force_scale, 0], [0, 0], [0, force_scale]])
        elif constraint == 'known_fn':
            f = np.array([known, v[0]*force_scale, v[1]*force_scale])
            d = np.array([[0, 0], [force_scale, 0], [0, force_scale]])
        elif constraint == 'axial':
            fn = v[0]*force_scale
            fl = (known-thermal_preload-fn*np.sin(aa))/np.cos(aa)
            f = np.array([fn, fl, v[1]*force_scale])
            d = np.array([[force_scale, 0], [-force_scale*np.tan(aa), 0], [0, force_scale]])
        elif constraint == 'wedge':
            n, mu, th = v[0]*force_scale, v[1], np.deg2rad(wedge_angle_deg)
            w = wedge_loads(n, mu, wedge_angle_deg, direction)
            f = np.array([w['fn'], 0., w['ft']])
            d = np.array([[force_scale*(np.cos(th)-direction*mu*np.sin(th)), -direction*n*np.sin(th)],
                          [0, 0],
                          [-force_scale*(np.sin(th)+direction*mu*np.cos(th)), -direction*n*np.cos(th)]])
        else:
            raise ValueError('Unknown force constraint')
        return f, d

    cache = {}
    def evaluate(v):
        key = tuple(v)
        if key not in cache:
            f, df = decode(v)
            out = force_forward(f[0], f[2], fl=f[1], tip_height=tip_height,
                                thermal_preload=thermal_preload, g=g, x=x, y=y,
                                optics=optics, boundary_mode=boundary_mode,
                                ray_mode=ray_mode, sensitivity=True,
                                moment_convention=moment_convention, refinement=refinement)
            cache.clear(); cache[key] = (out, out['force_jacobian']@df)
        return cache[key]
    bounds = ([0., 0.], [20., 1.]) if constraint == 'wedge' else ([-20., -20.], [20., 20.])
    if constraint in ['known_fl', 'axial']:
        bounds[0][0] = 0.
    fit = least_squares(lambda v: (evaluate(v)[0]['signal']-signal)/noise,
                        np.clip(initial, np.array(bounds[0])+1e-9, np.array(bounds[1])-1e-9),
                        jac=lambda v: evaluate(v)[1]/noise[:, None], bounds=bounds,
                        xtol=3e-12, ftol=3e-12, gtol=3e-12, max_nfev=40)
    pred, j = evaluate(fit.x)
    sv = np.linalg.svd(j/noise[:, None], compute_uv=False)
    condition = float(sv[0]/sv[-1]) if sv[-1] > 1e-14 else float('inf')
    f, _ = decode(fit.x)
    return dict(parameters=fit.x, fn=f[0], fl=f[1], ft=f[2],
                condition=condition, singular_values=sv,
                success=bool(fit.success and np.isfinite(condition) and condition < 1e8),
                at_bounds=bool(np.any(fit.active_mask)), residual_norm=float(np.linalg.norm(fit.fun)),
                nfev=fit.nfev, prediction=pred['signal'],
                covariance=np.linalg.pinv((j/noise[:, None]).T@(j/noise[:, None])),
                constraint=constraint, message=fit.message, moment_convention=moment_convention,
                captured_power_fraction=pred['captured_power_fraction'],
                force_singular_min=float(np.linalg.svd(pred['force_jacobian'][:, [0,2]]*force_scale, compute_uv=False)[-1]),
                aperture_warning=pred['aperture_warning'], saturation_warning=pred['saturation_warning'])
