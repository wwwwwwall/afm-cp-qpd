"""Independent 2D Foppl-von Karman plate finite elements, total potential.

BFS (C1 bicubic Hermite) bending and Q2 in-plane displacements, 5x5 Gauss
quadrature per rectangular element. Full-width clamped root, other boundaries
natural/free, centered point tip loads and offset couples. No CP curvature,
gamma_B or exponential torsion layer enters this solver.

Dimensionless displacements use L; energy uses B. Moderate rotations and
small strains (FvK), NOT an arbitrary-rotation geometrically exact shell.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def _hermite(s):
    return (np.array([1-3*s*s+2*s**3, s-2*s*s+s**3, 3*s*s-2*s**3, -s*s+s**3]),
            np.array([-6*s+6*s*s, 1-4*s+3*s*s, 6*s-6*s*s, -2*s+3*s*s]),
            np.array([-6+12*s, -4+6*s, 6-12*s, -2+6*s]))


def _q2(s):
    return (np.array([2*(s-.5)*(s-1), 4*s*(1-s), 2*s*(s-.5)]),
            np.array([4*s-3, 4-8*s, 4*s-1]))


def _bfs(s, t, dx, dy):
    hx, hy = _hermite(s), _hermite(t)
    vals = []
    # Node (ix,iy), DOF (value, dx*w_x, dy*w_y, dx*dy*w_xy).
    for deriv in [(0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (1, 1)]:
        aa, bb = deriv
        arr = []
        for ix in range(2):
            for iy in range(2):
                for kx, ky in [(0, 0), (1, 0), (0, 1), (1, 1)]:
                    arr.append(hx[aa][2*ix+kx]*hy[bb][2*iy+ky]/dx**aa/dy**bb)
        vals.append(np.array(arr))
    return vals


@dataclass
class PlateSolution:
    plate: object
    coefficients: np.ndarray
    log: list
    loads: dict

    def evaluate(self, x, y, path=None):
        return self.plate.evaluate(self.coefficients, x, y)

    def fixed_beam(self, x=.4, y=.04):
        from .cantilever import intersect_fixed_beam
        return intersect_fixed_beam(self, x, y, self.plate.g)

    def optical_signal(self, x=.4, y=.04, optics=None, ray_mode='space_fixed'):
        from .cp_qpd import optical_readout, Optics
        optics = optics or Optics()
        if ray_mode == 'space_fixed':
            state = self.fixed_beam(x, y)
        elif ray_mode == 'material_tracking':
            state = self.evaluate(x, y)
        else:
            raise ValueError('Unknown ray mode')
        return {**state, **optical_readout(state, x, y, self.plate.g, optics)}


class PlateBenchmark:
    def __init__(self, g, nx=12, ny=4, quadrature=5):
        if nx < 2 or ny < 2 or ny % 2:
            raise ValueError('nx>=2 and even ny>=2 required')
        self.g, self.nx, self.ny = g, nx, ny
        self.dx, self.dy = 1/nx, g.width/g.length/ny
        self.nu_nodes = (2*nx+1)*(2*ny+1)
        self.nw_nodes = (nx+1)*(ny+1)
        self.total_dof = 2*self.nu_nodes+4*self.nw_nodes
        free = np.ones(self.total_dof, dtype=bool)
        for j in range(2*ny+1):
            free[j] = free[self.nu_nodes+j] = False
        for j in range(ny+1):
            free[2*self.nu_nodes+4*j:2*self.nu_nodes+4*j+4] = False
        self.free = np.flatnonzero(free)
        self.reduced_index = np.full(self.total_dof, -1, int)
        self.reduced_index[self.free] = np.arange(len(self.free))
        points, weights = np.polynomial.legendre.leggauss(quadrature)
        points, weights = (points+1)/2, weights/2
        entries = {k: [[], [], []] for k in ['ux', 'uy', 'vx', 'vy', 'w', 'wx', 'wy', 'wxx', 'wyy', 'wxy']}
        wts = []
        row = 0
        for i in range(nx):
            for j in range(ny):
                uids, wids = self._element_ids(i, j)
                for ia, s in enumerate(points):
                    a, ad = _q2(s)
                    for ib, t in enumerate(points):
                        b, bd = _q2(t)
                        ux = np.outer(ad, b).ravel()/self.dx
                        uy = np.outer(a, bd).ravel()/self.dy
                        for key, ids, vals in [('ux', uids, ux), ('uy', uids, uy),
                                               ('vx', uids+self.nu_nodes, ux), ('vy', uids+self.nu_nodes, uy)]:
                            self._insert(entries[key], row, ids, vals)
                        for key, vals in zip(['w', 'wx', 'wy', 'wxx', 'wyy', 'wxy'], _bfs(s, t, self.dx, self.dy)):
                            self._insert(entries[key], row, wids, vals)
                        wts.append(weights[ia]*weights[ib]*self.dx*self.dy)
                        row += 1
        self.weights = np.array(wts)
        self.ops = {}
        for key, (rr, cc, vv) in entries.items():
            self.ops[key] = sparse.coo_matrix((vv, (rr, cc)), shape=(row, self.total_dof)).tocsr()[:, self.free]
        self.ndof = len(self.free)
        op = self.ops; wx, wy, wxx, wyy, wxy = (op[k] for k in ['wx', 'wy', 'wxx', 'wyy', 'wxy'])
        ww = sparse.diags(self.weights)
        nu = g.poisson
        self.kb = (wxx.T@ww@wxx+wyy.T@ww@wyy+nu*(wxx.T@ww@wyy+wyy.T@ww@wxx)
                   +2*(1-nu)*wxy.T@ww@wxy).tocsc()
        self.scale = 1/(g.delta*(1-nu**2))
        self.zero = np.zeros(self.ndof)
        self.klinear = self.energy_gradient_hessian(self.zero, self.zero, hessian=True)[2]
        # Diagonal scaling keeps Newton's residual and increments interpretable.
        self.preconditioner = 1/np.sqrt(np.maximum(self.klinear.diagonal(), 1e-15))

    @staticmethod
    def _insert(entry, row, ids, vals):
        rr, cc, vv = entry
        rr.extend([row]*len(ids)); cc.extend(ids.tolist()); vv.extend(vals.tolist())

    def _element_ids(self, i, j):
        uids = np.array([(2*i+a)*(2*self.ny+1)+2*j+b for a in range(3) for b in range(3)])
        wids = np.array([2*self.nu_nodes+4*((i+a)*(self.ny+1)+j+b)+k
                         for a in range(2) for b in range(2) for k in range(4)])
        return uids, wids

    def point_operators(self, x, y):
        if not -.5-1e-13 <= x <= .5+1e-13 or abs(y) > self.g.width/(2*self.g.length)+1e-13:
            raise ValueError('Point outside plate')
        sx = np.clip((x+.5)/self.dx, 0, self.nx)
        sy = np.clip((y+self.g.width/(2*self.g.length))/self.dy, 0, self.ny)
        i, j = min(int(sx), self.nx-1), min(int(sy), self.ny-1)
        a, ad = _q2(sx-i); b, bd = _q2(sy-j)
        uids, wids = self._element_ids(i, j)
        out = {}
        for name, ids, vals in [('u', uids, np.outer(a, b).ravel()),
                               ('ux', uids, np.outer(ad, b).ravel()/self.dx),
                               ('uy', uids, np.outer(a, bd).ravel()/self.dy),
                               ('v', uids+self.nu_nodes, np.outer(a, b).ravel()),
                               ('vx', uids+self.nu_nodes, np.outer(ad, b).ravel()/self.dx),
                               ('vy', uids+self.nu_nodes, np.outer(a, bd).ravel()/self.dy)]:
            full = np.zeros(self.total_dof); full[ids] = vals; out[name] = full[self.free]
        for name, vals in zip(['w', 'wx', 'wy', 'wxx', 'wyy', 'wxy'], _bfs(sx-i, sy-j, self.dx, self.dy)):
            full = np.zeros(self.total_dof); full[wids] = vals; out[name] = full[self.free]
        return out

    def load_vector(self, fn, fl, ft, tip_height, thermal_preload=0., moment_convention='cross_product'):
        # Deliberately independent of CP gamma, curvature and torsion mapping.
        fbeam = self.g.rotation.T@np.array([-fl, ft, -fn])
        couple = np.cross([0., 0., -tip_height], fbeam)
        if moment_convention != 'cross_product':
            raise ValueError('Only the right-handed cross-product moment convention is supported')
        op = self.point_operators(.5, 0.)
        factor = self.g.length/self.g.bending
        vec = factor*(fbeam[0]*op['u']+fbeam[1]*op['v']+fbeam[2]*op['w'])
        vec += (-couple[1]*op['wx']+couple[0]*op['wy'])/self.g.bending
        # Equivalent centroidal thermal compression is distributed on end edge.
        if thermal_preload:
            pts, wts = np.polynomial.legendre.leggauss(8)
            for s, wt in zip(pts, wts/2):
                ey = s*self.g.width/(2*self.g.length)
                vec -= factor*thermal_preload*wt*self.point_operators(.5, ey)['u']
        return vec

    def energy_gradient_hessian(self, d, external, hessian=False):
        o, wt, nu, scale = self.ops, self.weights, self.g.poisson, self.scale
        wx, wy = o['wx']@d, o['wy']@d
        ex = o['ux']@d+.5*wx**2
        ey = o['vy']@d+.5*wy**2
        gam = (o['uy']+o['vx'])@d+wx*wy
        nxx, nyy, nxy = scale*(ex+nu*ey), scale*(ey+nu*ex), scale*(1-nu)*gam/2
        bx = o['ux']+o['wx'].multiply(wx[:, None])
        by = o['vy']+o['wy'].multiply(wy[:, None])
        bs = o['uy']+o['vx']+o['wx'].multiply(wy[:, None])+o['wy'].multiply(wx[:, None])
        energy = .5*d@(self.kb@d)+.5*np.sum(wt*(ex*nxx+ey*nyy+gam*nxy))-d@external
        grad = self.kb@d+bx.T@(wt*nxx)+by.T@(wt*nyy)+bs.T@(wt*nxy)-external
        if not hessian:
            return float(energy), np.asarray(grad)
        def wmat(arr):
            return sparse.diags(wt*arr)
        h = self.kb+scale*(bx.T@wmat(np.ones_like(wt))@bx+by.T@wmat(np.ones_like(wt))@by
                           +nu*(bx.T@wmat(np.ones_like(wt))@by+by.T@wmat(np.ones_like(wt))@bx)
                           +(1-nu)/2*bs.T@wmat(np.ones_like(wt))@bs)
        h += o['wx'].T@wmat(nxx)@o['wx']+o['wy'].T@wmat(nyy)@o['wy']
        h += o['wx'].T@wmat(nxy)@o['wy']+o['wy'].T@wmat(nxy)@o['wx']
        return float(energy), np.asarray(grad), h.tocsc()

    def solve(self, fn, fl=0., ft=0., tip_height=10e-6, thermal_preload=0.,
              nonlinear=True, steps=4, initial=None, tolerance=2e-9, moment_convention='cross_product'):
        load = self.load_vector(fn, fl, ft, tip_height, thermal_preload, moment_convention)
        logs = []
        if not nonlinear:
            d = spsolve(self.klinear, load)
            logs.append(dict(step=1, iteration=0, relative_residual=float(np.linalg.norm(self.klinear@d-load)/max(np.linalg.norm(load), 1e-30)), energy=float(.5*d@(self.klinear@d)-d@load)))
        else:
            d = self.zero.copy() if initial is None else np.asarray(initial).copy()
            for step in range(1, steps+1):
                ext = load*step/steps
                for it in range(45):
                    energy, grad, h = self.energy_gradient_hessian(d, ext, True)
                    scaled = grad*self.preconditioner
                    relative = np.linalg.norm(scaled)/max(np.linalg.norm(ext*self.preconditioner), 1e-12)
                    logs.append(dict(step=step, iteration=it, relative_residual=float(relative), energy=energy))
                    if relative < tolerance:
                        break
                    scaling = sparse.diags(self.preconditioner)
                    hs = (scaling@h@scaling).tocsc()
                    delta = self.preconditioner*spsolve(hs, -grad*self.preconditioner)
                    directional = grad@delta
                    if directional >= 0:
                        raise RuntimeError('Plate Hessian lost stable equilibrium; reduce load or continue branch')
                    for bt in range(24):
                        factor = .5**bt
                        trial = d+factor*delta
                        ee, _ = self.energy_gradient_hessian(trial, ext)
                        # Near equilibrium, cancellation limits energy decrease;
                        # accept a residual-reducing Newton step as well.
                        _, trial_grad = self.energy_gradient_hessian(trial, ext)
                        decreases_residual = np.linalg.norm(trial_grad*self.preconditioner) < .9*np.linalg.norm(scaled)
                        if ee <= energy+1e-4*factor*directional+3e-15*max(1., abs(energy)) or decreases_residual:
                            d = trial
                            break
                    else:
                        raise RuntimeError(f'Plate energy line search failed: step={step}, it={it}, relative={relative}, E={energy}, gd={directional}')
                else:
                    raise RuntimeError(f'Plate Newton did not converge: {relative}')
        return PlateSolution(self, d, logs, dict(fn=fn, fl=fl, ft=ft, tip_height=tip_height,
                                                thermal_preload=thermal_preload, nonlinear=nonlinear,
                                                nx=self.nx, ny=self.ny, ndof=self.ndof,
                                                moment_convention=moment_convention))

    def evaluate(self, d, x, y):
        op = self.point_operators(x, y)
        vals = {key: value@d for key, value in op.items()}
        r = np.array([x+.5+vals['u'], y+vals['v'], vals['w']])
        tangents = np.array([[1+vals['ux'], vals['uy']], [vals['vx'], 1+vals['vy']],
                             [vals['wx'], vals['wy']]])
        n = np.cross(tangents[:, 0], tangents[:, 1]); n /= np.linalg.norm(n)
        return dict(position=self.g.length*r, normal=n, surface_tangents=tangents,
                    position_coordinate_derivatives=self.g.length*tangents,
                    displacement_dimensionless=np.array([vals['u'], vals['v'], vals['w']]),
                    slopes=np.array([vals['wx'], vals['wy']]))
