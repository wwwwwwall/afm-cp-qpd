"""Minimal end-to-end example: forward model -> QPD signal -> force inversion,
then the same load applied to the independent nonlinear FvK plate benchmark.

Run:  python examples/quickstart.py
"""
from dataclasses import replace
import numpy as np
from cpqpd.cp_qpd import Geometry, Optics, force_forward
from cpqpd.cantilever import constrained_inverse
from cpqpd.plate_benchmark import PlateBenchmark

g = Geometry()                                   # 150 x 30 x 1 um Si cantilever, 12 deg mount
op = Optics(waist=5e-4, aperture_half_width=1.5e-3, quadrant_gap=30e-6, roll_deg=3)
FN, FT = 80e-9, 20e-9                            # tip normal / lateral force, N

# 1) Forward: refined CP cantilever, laser fixed in the lab frame, finite-aperture QPD.
state = force_forward(FN, FT, g=g, optics=op, x=.4, y=.04,
                      boundary_mode='cantilever_refined', ray_mode='space_fixed', sensitivity=True)
print('normalized QPD signal [vert, lat]:', state['signal'])
print('force Jacobian d(signal)/d(FN,FL,FT):\n', state['force_jacobian'])

# 2) Inverse: two signals -> two unknowns (FN, FT) with FL known (= 0 here).
fit = constrained_inverse(state['signal'], g, op, x=.4, y=.04, constraint='known_fl', known=0.,
                          boundary_mode='cantilever_refined')
print(f"recovered FN = {fit['fn']*1e9:.4f} nN, FT = {fit['ft']*1e9:.4f} nN (truth {FN*1e9}, {FT*1e9})")

# 3) Independent check: nonlinear FvK plate (C1 BFS + Q2 elements), coarse mesh.
plate = PlateBenchmark(replace(g, thickness=.5e-6), nx=6, ny=2)
sol = plate.solve(FN, ft=FT)
beam = sol.fixed_beam(x=.4, y=.04)
print('plate relative residual:', sol.log[-1]['relative_residual'])
print('plate surface normal at laser spot:', np.round(beam['normal'], 6))
