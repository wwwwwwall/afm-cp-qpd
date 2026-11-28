"""A3/A4 ribbon plus opt-in clamped CP reduction and fixed incident beam.

This is a small-strain CP ribbon prototype, NOT a solved clamped AFM shell.
Coordinates x=u/L, y=v/L. Parameters z=(p,q,t) are dimensionless:
p=P L²/(B W), q=M L/(B W), t=tau L. M is the edge bending resultant.
The Gauss-Codazzi residual of the approximate fundamental forms is retained.
The original three-parameter defaults are unchanged. Advanced four-parameter
cantilever and physical force interfaces are dispatched at the end of the file.
"""
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.special import erf


@dataclass(frozen=True)
class Geometry:
    length: float = 150e-6
    width: float = 30e-6
    thickness: float = 1e-6
    young_3d: float = 169e9
    poisson: float = 0.22
    mount_deg: float = 12.0

    def __post_init__(self):
        if min(self.length, self.width, self.thickness, self.young_3d) <= 0:
            raise ValueError("Positive dimensions and modulus required")
        if not -1 < self.poisson < 0.5:
            raise ValueError("Invalid isotropic Poisson ratio")

    @property
    def young_2d(self):
        return self.young_3d * self.thickness

    @property
    def bending(self):
        return self.young_2d * self.thickness**2 / (12 * (1-self.poisson**2))

    @property
    def delta(self):
        return self.bending / (self.young_2d * self.length**2)

    @property
    def rotation(self):
        a = np.deg2rad(self.mount_deg)
        return np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0],
                         [np.sin(a), 0, np.cos(a)]])

    def dimensional(self, z):
        p, q, t = np.asarray(z, dtype=float)
        return {"axial_resultant_N": p*self.bending*self.width/self.length**2,
                "edge_bending_resultant_Nm": q*self.bending*self.width/self.length,
                "twist_rate_per_m": t/self.length,
                "A6_twisting_edge_component_Nm": self.bending*(1-self.poisson)*t/self.length*self.width}


def cos_sqrt(p, x):
    """Entire function cos(sqrt(p)*x), including p=0 and tension p<0."""
    if abs(p) < 1e-7:
        return 1-p*x*x/2+p*p*x**4/24-p**3*x**6/720
    return np.cos(np.sqrt(p+0j)*x)


def forms(x, z, g=Geometry()):
    p, q, t = z
    nu, d = g.poisson, g.delta
    a = np.diag(np.array([1-2*d*p-nu*t*t*x*x, 1+2*nu*d*p+t*t*x*x], dtype=complex))
    ax = np.diag(np.array([-2*nu*t*t*x, 2*t*t*x], dtype=complex))
    b = np.array([[-q*cos_sqrt(p, x)/cos_sqrt(p, .5), t], [t, 0]], dtype=complex)
    return a, ax, b


def connection(x, z, axis, g=Geometry()):
    """F_,axis = F C_axis, F=(t_u,t_v,n). No Euclidean-metric shortcut."""
    a, ax, b = forms(x, z, g)
    e, gg, ep, gp = a[0, 0], a[1, 1], ax[0, 0], ax[1, 1]
    c = np.zeros((3, 3), dtype=complex)
    if axis == 0:
        c[0, 0], c[1, 1] = ep/(2*e), gp/(2*gg)
    else:
        c[0, 1], c[1, 0] = -gp/(2*e), gp/(2*gg)
    c[2, :2] = b[axis, :]
    c[:2, 2] = -b[:, axis]/np.array([e, gg])
    return c


def validate(z, x, y, g):
    z = np.asarray(z, dtype=float)
    if z.shape != (3,) or not np.all(np.isfinite(z)):
        raise ValueError("z must be finite (p,q,t)")
    if not -.5 <= x <= .5 or abs(y) > g.width/(2*g.length)+1e-14:
        raise ValueError("Laser point lies outside the ribbon")
    # Restrict to the first nonsingular load branch; no buckling claim is made.
    if z[0] >= np.pi**2-1e-5:
        raise ValueError("A4 first pole p=pi² reached; branch continuation is required")
    for xx in [-.5, 0, .5]:
        if np.min(np.linalg.eigvalsh(forms(xx, z, g)[0].real)) <= 0:
            raise ValueError("Non-positive metric; CP small-strain branch invalid")
    return z


def reconstruct(z, x=.4, y=0., g=Geometry(), path="uv", sensitivity=False,
                rtol=2e-9, atol=2e-11):
    """Transport from (-1/2,0). uv=longitudinal then transverse; vu=reverse.

    Seed fixes only a point frame (NOT a whole clamped edge). r is in metres.
    Sensitivities solve the variational ODE, using complex-step derivatives
    of the known connection coefficients. No finite-difference forward solves.
    """
    z = validate(z, x, y, g)
    if path not in ("uv", "vu"):
        raise ValueError("path must be uv or vu")
    a0 = forms(-.5, z, g)[0].real
    frame0 = np.diag([np.sqrt(a0[0, 0]), np.sqrt(a0[1, 1]), 1.])
    state = np.concatenate([frame0.ravel(), np.zeros(3)])
    eps = 1e-25
    if sensitivity:
        ds = np.zeros((3, 12))
        for j in range(3):
            zz = z.astype(complex); zz[j] += 1j*eps
            aa = forms(-.5, zz, g)[0]
            ff = np.diag([np.sqrt(aa[0, 0]), np.sqrt(aa[1, 1]), 1.])
            ds[j, :9] = ff.imag.ravel()/eps
        state = np.concatenate([state, ds.ravel()])

    # Each segment specifies its direction and fixed other coordinate.
    segs = [(0, -.5, x, 0.), (1, 0., y, x)] if path == "uv" else [
        (1, 0., y, -.5), (0, -.5, x, y)]
    for axis, start, end, fixed in segs:
        if start == end:
            continue

        def rhs(s, state):
            xx = s if axis == 0 else fixed
            cc = connection(xx, z, axis, g).real
            ff = state[:9].reshape(3, 3)
            base = np.concatenate([(ff@cc).ravel(), ff[:, axis]])
            if not sensitivity:
                return base
            dd = state[12:].reshape(3, 12)
            out = np.empty_like(dd)
            for j in range(3):
                zz = z.astype(complex); zz[j] += 1j*eps
                dc = connection(xx, zz, axis, g).imag/eps
                df = dd[j, :9].reshape(3, 3)
                out[j, :9] = (df@cc+ff@dc).ravel()
                out[j, 9:] = df[:, axis]
            return np.concatenate([base, out.ravel()])

        sol = solve_ivp(rhs, (start, end), state, method="DOP853", rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(sol.message)
        state = sol.y[:, -1]
    f = state[:9].reshape(3, 3)
    a = forms(x, z, g)[0].real
    nraw = f[:, 2]
    n = nraw/np.linalg.norm(nraw)
    out = {"frame": f, "normal": n, "position": g.length*state[9:12],
           "metric_error": float(np.max(np.abs(f.T@f-np.block([[a, np.zeros((2, 1))],
                                                             [np.zeros((1, 2)), np.ones((1, 1))]]))))}
    if sensitivity:
        dd = state[12:].reshape(3, 12)
        out["dnormal"] = (np.eye(3)-np.outer(n, n))@dd[:, :9].reshape(3, 3, 3)[:, :, 2].T/np.linalg.norm(nraw)
        out["dposition"] = g.length*dd[:, 9:].T
    return out


@dataclass(frozen=True)
class Optics:
    distance: float = .03
    waist: float = .02  # Gaussian intensity 1/e² radius at detector, m
    gain: float = 1.0   # illustrative normalized voltage gain, NOT instrument calibration
    roll_deg: float = 0.
    aperture_half_width: float | None = None
    quadrant_gap: float = 0.0  # full dead stripe width in each detector axis
    minimum_captured_power: float = 1e-12

    def __post_init__(self):
        if min(self.distance, self.waist, self.gain) <= 0:
            raise ValueError("Positive optical distance, waist and gain required")
        if self.aperture_half_width is not None and self.aperture_half_width <= 0:
            raise ValueError("Positive detector half aperture required")
        if self.quadrant_gap < 0 or (self.aperture_half_width is not None
                                    and self.quadrant_gap >= 2*self.aperture_half_width):
            raise ValueError('Gap must fit within the detector aperture')
        if not 0 < self.minimum_captured_power < 1:
            raise ValueError('Power threshold must be between zero and one')


def quadrant_response(xy, optics=Optics()):
    """Normalized Gaussian quadrant currents and exact centroid derivatives.

    Finite rectangular aperture [-a,a]^2, dead stripes |s|<gap/2. Signals are
    differences divided by the DETECTED sum current, not incident power.
    A near-dark detector raises instead of returning meaningless voltage.
    """
    from scipy.special import ndtr
    xy = np.asarray(xy, float)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError('Two finite detector coordinates required')
    sigma = optics.waist/2  # intensity exp(-2r²/w²)
    a = np.inf if optics.aperture_half_width is None else optics.aperture_half_width
    gap = optics.quadrant_gap/2

    def interval(lo, hi):
        zl, zh = (lo-xy)/sigma, (hi-xy)/sigma
        # Tail symmetry avoids cancellation when both limits are positive.
        power = np.where(zl > 0, ndtr(-zl)-ndtr(-zh), ndtr(zh)-ndtr(zl))
        density_l = np.exp(-zl**2/2)/np.sqrt(2*np.pi)
        density_h = np.exp(-zh**2/2)/np.sqrt(2*np.pi)
        return power, (density_l-density_h)/sigma

    right, dright = interval(gap, a)
    left, dleft = interval(-a, -gap)
    total = right+left
    power = float(np.prod(total))
    if power < optics.minimum_captured_power:
        raise ValueError(f'Detector captured power {power:.3e} is below reliable normalization threshold')
    normalized = (right-left)/total
    derivative = ((dright-dleft)*total-(right-left)*(dright+dleft))/total**2
    currents = np.outer([left[0], right[0]], [left[1], right[1]])
    return dict(signal=optics.gain*normalized, centroid_derivative=optics.gain*derivative,
                quadrant_currents=currents, captured_power_fraction=power,
                aperture_warning=bool(power < .99),
                saturation_warning=bool(np.any(np.abs(normalized) > .98)))


def _unit(v):
    return v/np.linalg.norm(v)


def optical_readout(state, x=.4, y=0., g=Geometry(), optics=Optics()):
    """Exact reflection and finite-aperture/gap Gaussian quadrant currents.

    The supplied surface state may be material-tracking or an implicitly solved
    fixed-ray intersection. Its position/normal sensitivities include that choice.
    """
    rotation = g.rotation
    k = np.array([0., 0., -1.])
    n0 = rotation[:, 2]
    d0 = k-2*np.dot(k, n0)*n0
    ev = _unit(rotation[:, 0]-np.dot(rotation[:, 0], d0)*d0)
    el = np.cross(d0, ev)
    roll = np.deg2rad(optics.roll_deg)
    axes = np.array([np.cos(roll)*ev+np.sin(roll)*el,
                     -np.sin(roll)*ev+np.cos(roll)*el])
    ref = rotation@np.array([g.length*(x+.5), g.length*y, 0.])
    center = ref+optics.distance*d0
    r = rotation@state["position"]
    n = rotation@state["normal"]
    d = k-2*np.dot(k, n)*n
    numerator, denominator = np.dot(center-r, d0), np.dot(d, d0)
    if denominator <= 1e-8:
        raise ValueError("Reflected ray misses the forward detector plane")
    ell = numerator/denominator
    if ell <= 0:
        raise ValueError("Detector lies behind the reflected ray")
    xy = axes@(r+ell*d-center)
    detector = quadrant_response(xy, optics)
    out = {**detector, "detector_xy": xy}
    if "dnormal" in state:
        dn = rotation@state["dnormal"]
        dr = rotation@state["dposition"]
        dd = -2*(np.outer(n, k@dn)+np.dot(k, n)*dn)
        dl = ((-d0@dr)*denominator-numerator*(d0@dd))/denominator**2
        dxy = axes@(dr+np.outer(d, dl)+ell*dd)
        out["jacobian"] = detector['centroid_derivative'][:, None]*dxy
    return out


def forward(z, x=.4, y=0., g=Geometry(), optics=Optics(), sensitivity=False, path="uv"):
    state = reconstruct(z, x, y, g, path=path, sensitivity=sensitivity)
    return {**state, **optical_readout(state, x, y, g, optics)}


def inverse_known_p(signal, p, initial=(.02, .02), x=.4, y=0., g=Geometry(),
                    optics=Optics(), sigma=1., bounds=((-0.35, -0.2), (.35, .2))):
    """Local bounded inverse for q,t with p supplied externally.

    sigma is normalized QPD standard deviation. Covariance is a local linear
    approximation; it excludes forward-model bias and parameter calibration.
    """
    target = np.asarray(signal, dtype=float)
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), (2,))
    if target.shape != (2,) or not np.all(np.isfinite(target)) or np.any(sigma <= 0):
        raise ValueError("Two finite signals and positive noise scales required")
    cache = {}

    def evaluate(qt):
        key = tuple(qt)
        if key not in cache:
            cache.clear()
            cache[key] = forward((p, *qt), x, y, g, optics, sensitivity=True)
        return cache[key]

    fit = least_squares(lambda qt: (evaluate(qt)["signal"]-target)/sigma,
                        initial, jac=lambda qt: evaluate(qt)["jacobian"][:, 1:]/sigma[:, None],
                        bounds=bounds, xtol=1e-11, ftol=1e-11, gtol=1e-11, max_nfev=60)
    j = evaluate(fit.x)["jacobian"][:, 1:]/sigma[:, None]
    sv = np.linalg.svd(j, compute_uv=False)
    condition = float(sv[0]/sv[-1]) if sv[-1] > 1e-12 else float("inf")
    cov = np.linalg.inv(j.T@j) if np.isfinite(condition) and condition < 1e8 else None
    return {"qt": fit.x, "success": bool(fit.success and condition < 1e8),
            "message": fit.message, "residual_norm": float(np.linalg.norm(fit.fun)),
            "condition": condition, "singular_values": sv, "covariance": cov,
            "nfev": fit.nfev, "at_bounds": bool(np.any(fit.active_mask))}


def compatibility(x, z, g=Geometry()):
    """Exact Gauss-Codazzi residuals of approximate a,b (dimensionless)."""
    p, q, t = z
    a, ax, b = (v.real for v in forms(x, z, g))
    e, gg = a[0, 0], a[1, 1]
    ep, gp = ax[0, 0], ax[1, 1]
    gpp = 2*t*t
    k_intrinsic = -gpp/(2*e*gg)+gp*(ep*gg+e*gp)/(4*(e*gg)**2)
    k_extrinsic = np.linalg.det(b)/np.linalg.det(a)
    cu, cv = connection(x, z, 0, g).real, connection(x, z, 1, g).real
    zz = np.asarray(z, dtype=complex)
    # x derivative by centered difference; residual diagnostic only.
    dx = 1e-5
    dcv = (connection(x+dx, zz, 1, g).real-connection(x-dx, zz, 1, g).real)/(2*dx)
    curvature_matrix = dcv+cu@cv-cv@cu
    return {"gauss": float(k_intrinsic-k_extrinsic),
            "connection_curvature_norm": float(np.linalg.norm(curvature_matrix)),
            "max_stretch_strain": float(np.max(np.abs((a-np.eye(2))/2))),
            "h_max_curvature": float(g.thickness/g.length*np.max(np.abs(np.linalg.eigvals(np.linalg.solve(a, b)))))}


def tip_load_components(fn, fl, ft, tip_height, g=Geometry()):
    """Undeformed-frame load bookkeeping; NOT a nonlinear CP boundary map.

    Sample force on tip is (-F_L, F_T, -F_N), tip offset (0,0,-H).
    Reports all force and moment components, including omitted edgewise bend.
    """
    f = g.rotation.T@np.array([-fl, ft, -fn])
    m_tip = np.cross(np.array([0., 0., -tip_height]), f)
    m_root = np.cross(np.array([g.length, 0., -tip_height]), f)
    return {"compression_N": float(-f[0]), "force_beam_N": f,
            "tip_moment_beam_Nm": m_tip, "root_moment_beam_Nm": m_root}


# Preserve the first-stage implementations and defaults; advanced paths opt in.
_strip_forms = forms
_strip_connection = connection
_strip_reconstruct = reconstruct
_strip_forward = forward
_strip_compatibility = compatibility


def forms(x, z, g=Geometry(), boundary_mode="strip_a3", y=0., eq_x=.4):
    if boundary_mode == "strip_a3":
        return _strip_forms(x, z, g)
    from .cantilever import fundamental_forms
    return fundamental_forms(x, y, z, g, boundary_mode, eq_x)[:3]


def connection(x, z, axis, g=Geometry(), boundary_mode="strip_a3", y=0., eq_x=.4):
    if boundary_mode == "strip_a3":
        return _strip_connection(x, z, axis, g)
    from .cantilever import coefficients
    return coefficients(x, y, z, axis, g, boundary_mode, eq_x)


def reconstruct(z, x=.4, y=0., g=Geometry(), path="uv", sensitivity=False,
                rtol=2e-9, atol=2e-11, boundary_mode="strip_a3"):
    if boundary_mode == "strip_a3":
        return _strip_reconstruct(z, x, y, g, path, sensitivity, rtol, atol)
    from .cantilever import CPTransport
    return CPTransport(z, g, boundary_mode, eq_x=x, sensitivity=sensitivity).evaluate(x, y, path)


def forward(z, x=.4, y=0., g=Geometry(), optics=Optics(), sensitivity=False,
            path="uv", boundary_mode="strip_a3", ray_mode="material_tracking", refinement=None):
    if boundary_mode == "strip_a3" and ray_mode == "material_tracking":
        return _strip_forward(z, x, y, g, optics, sensitivity, path)
    from .cantilever import CPTransport, intersect_fixed_beam
    if boundary_mode == 'cantilever_refined':
        from .refined import RefinedSurface, Refinement
        transport = RefinedSurface(z, g, refinement or Refinement(), sensitivity=sensitivity)
    else:
        transport = CPTransport(z, g, boundary_mode, eq_x=x, sensitivity=sensitivity)
    if ray_mode == "material_tracking":
        state = transport.evaluate(x, y, path)
        state.update(spot_coordinates=np.array([x, y]), spot_drift=np.zeros(2))
    elif ray_mode == "space_fixed":
        if path != 'uv':
            raise ValueError('Fixed beam uses the uv embedding; vu remains a residual diagnostic')
        state = intersect_fixed_beam(transport, x, y, g, sensitivity)
    else:
        raise ValueError('Unknown ray_mode')
    return {**state, **optical_readout(state, x, y, g, optics)}


def compatibility(x, z, g=Geometry(), boundary_mode="strip_a3", y=0.):
    if boundary_mode == "strip_a3":
        return _strip_compatibility(x, z, g)
    from .cantilever import residuals
    return residuals(x, y, z, g, boundary_mode)


def cantilever_loads(fn, fl, ft, tip_height, g=Geometry(), thermal_preload=0., moment_convention='cross_product'):
    """Laboratory force to cantilever parameters; four dimensionless variables."""
    from .cantilever import load_parameters
    return load_parameters(fn, fl, ft, tip_height, g, thermal_preload, moment_convention)


def force_forward(fn, ft, fl=0., tip_height=10e-6, thermal_preload=0.,
                  g=Geometry(), x=.4, y=.04, optics=Optics(),
                  boundary_mode='cantilever_cp', ray_mode='space_fixed', sensitivity=False,
                  moment_convention='cross_product', refinement=None):
    mapped = cantilever_loads(fn, fl, ft, tip_height, g, thermal_preload, moment_convention)
    state = forward(mapped['z'], x, y, g, optics, sensitivity,
                    boundary_mode=boundary_mode, ray_mode=ray_mode, refinement=refinement)
    if sensitivity:
        state['force_jacobian'] = state['jacobian']@mapped['dz_dforces']
    state['loads'] = mapped
    return state
