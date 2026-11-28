"""Independent limits, invariants, sensitivity, and identifiability checks."""
import numpy as np
import pytest
from cpqpd.cp_qpd import (Geometry, Optics, forms, connection, reconstruct, forward,
                        inverse_known_p, compatibility, tip_load_components)


def test_units_and_tip_resultants():
    g = Geometry()
    assert g.bending == pytest.approx(g.young_3d*g.thickness**3/(12*(1-g.poisson**2)))
    fn, fl, ft, height = 1e-6, 2e-7, 3e-7, 10e-6
    mapped = tip_load_components(fn, fl, ft, height, g)
    a = np.deg2rad(g.mount_deg)
    assert mapped['compression_N'] == pytest.approx(fn*np.sin(a)+fl*np.cos(a))
    assert mapped['tip_moment_beam_Nm'][0] == pytest.approx(ft*height)


def test_zero_load_flat_frame_and_optical_zero():
    s = forward([0, 0, 0], y=.07)
    np.testing.assert_allclose(s['normal'], [0, 0, 1], atol=1e-13)
    np.testing.assert_allclose(s['position'], Geometry().length*np.array([.9, .07, 0]), atol=1e-15)
    np.testing.assert_allclose(s['signal'], 0, atol=1e-13)


def test_finite_rotation_circular_arc_at_zero_compression():
    q, x, g = 1.1, .4, Geometry()
    theta = q*(x+.5)
    s = reconstruct([0, q, 0], x=x)
    np.testing.assert_allclose(s['normal'], [np.sin(theta), 0, np.cos(theta)], atol=1e-8)
    np.testing.assert_allclose(s['position']/g.length,
                               [np.sin(theta)/q, 0, (np.cos(theta)-1)/q], atol=1e-8)


@pytest.mark.parametrize('p', [0., -2., 3.])
def test_compression_tension_planar_exact_limit(p):
    q, x, g = .04, .4, Geometry()
    e = forms(x, [p, q, 0], g)[0][0, 0].real
    if p > 0:
        integral = (np.sin(np.sqrt(p)*x)+np.sin(np.sqrt(p)/2))/(np.sqrt(p)*np.cos(np.sqrt(p)/2))
    elif p < 0:
        root = np.sqrt(-p)
        integral = (np.sinh(root*x)+np.sinh(root/2))/(root*np.cosh(root/2))
    else:
        integral = x+.5
    theta = q*integral/np.sqrt(e)
    s = reconstruct([p, q, 0], x=x)
    np.testing.assert_allclose(s['normal'], [np.sin(theta), 0, np.cos(theta)], atol=1e-8)


def test_metric_and_unit_normal_preserved():
    s = reconstruct([3., .06, .1], y=.08, sensitivity=True)
    assert s['metric_error'] < 1e-8
    assert np.linalg.norm(s['normal']) == pytest.approx(1., abs=1e-12)
    np.testing.assert_allclose(s['normal']@s['dnormal'], 0., atol=1e-9)


@pytest.mark.parametrize('z', [[0, .04, .06], [3., .06, -.08], [-1., -.03, .05]])
def test_variational_jacobian_against_independent_forward_differences(z):
    z = np.array(z, float)
    s = forward(z, y=.06, sensitivity=True)
    h = 2e-5
    fd = np.column_stack([(forward(z+np.eye(3)[j]*h, y=.06)['signal']
                           -forward(z-np.eye(3)[j]*h, y=.06)['signal'])/(2*h) for j in range(3)])
    np.testing.assert_allclose(s['jacobian'], fd, rtol=2e-5, atol=2e-7)


def test_planar_bend_does_not_invent_lateral_crosstalk():
    # At a centered spot, exact reflection symmetry enforces zero lateral signal.
    # Off-center material tracking also detects tiny Poisson expansion in y.
    assert abs(forward([3., .06, 0.], y=0.)['signal'][1]) < 1e-12
    assert abs(forward([3., .06, 0.], y=.08)['signal'][1]) < 1e-7


def test_twist_parity_and_spot_offset_leakage():
    plus = forward([0, 0, .08], y=0)['signal']
    minus = forward([0, 0, -.08], y=0)['signal']
    assert plus[0] == pytest.approx(minus[0], abs=1e-10)
    assert plus[1] == pytest.approx(-minus[1], abs=1e-10)
    plus = forward([0, 0, .08], y=.06)['signal'][0]
    minus = forward([0, 0, -.08], y=.06)['signal'][0]
    assert abs(plus-minus) > .001


def test_known_p_inverse_on_synthetic_data():
    truth = np.array([.065, -.075])
    signal = forward([3., *truth], y=.06)['signal']
    fit = inverse_known_p(signal, 3., y=.06)
    assert fit['success'] and not fit['at_bounds']
    np.testing.assert_allclose(fit['qt'], truth, atol=1e-7)


def test_two_signals_three_loads_have_null_direction():
    j = forward([3., .06, .08], y=.06, sensitivity=True)['jacobian']
    _, _, vh = np.linalg.svd(j, full_matrices=True)
    assert j.shape == (2, 3)
    np.testing.assert_allclose(j@vh[-1], 0., atol=1e-12)


def test_gmc_and_path_error_are_measured_not_silently_zeroed():
    z = [3., .06, .1]
    s1 = reconstruct(z, y=.08, path='uv')
    s2 = reconstruct(z, y=.08, path='vu')
    assert np.linalg.norm(s1['normal']-s2['normal']) > 1e-8
    assert compatibility(.3, z)['connection_curvature_norm'] > 0
    assert abs(compatibility(.3, [0, .06, 0])['gauss']) < 1e-12


def test_pole_domain_and_invalid_optics():
    for z in [[np.pi**2, .1, .1], [0, np.nan, 0]]:
        with pytest.raises(ValueError):
            reconstruct(z)
    with pytest.raises(ValueError):
        reconstruct([0, 0, 0], y=.2)
    with pytest.raises(ValueError):
        Optics(waist=0)


# Stage 2: the original sixteen parametrized cases above are unchanged.
from dataclasses import replace
from cpqpd.cantilever import (cantilever_curvature, gamma_b, torsion_decay,
                            CPTransport, constrained_inverse, wedge_loads,
                            root_layer_balance_residual)
from cpqpd.cp_qpd import cantilever_loads, force_forward
from cpqpd.plate_benchmark import PlateBenchmark


def test_stage2_small_load_euler_bernoulli_and_equivalent_slope():
    # Machine-precision small-load limit: no finite-angle sin(theta) error.
    qq, qm, x = 1e-10, -2e-11, .4
    theta = qq*(x+.5)*(2-(x+.5))/2+qm*(x+.5)
    for mode in ['cantilever_cp', 'cantilever_eq']:
        state = reconstruct([0, qq, qm, 0], x=x, boundary_mode=mode)
        assert abs(state['normal'][0]-theta) < 2e-16
    assert cantilever_curvature(.5, 0, qq, qm).real == pytest.approx(-qm, abs=1e-25)


def test_stage2_clamped_pole_and_tension_extension():
    with pytest.raises(ValueError):
        reconstruct([np.pi**2/4, .02, 0, 0], boundary_mode='cantilever_cp')
    vals = [cantilever_curvature(.2, p, .08, -.002).real for p in [-1e-9, 0, 1e-9]]
    assert max(vals)-min(vals) < 1e-9
    assert np.isfinite(reconstruct([-1., .02, 0., .01], boundary_mode='cantilever_cp')['normal']).all()


def test_stage2_full_width_root_exactly_clamped():
    z = [.4, .08, -.002, .04]
    for y in np.linspace(-.1, .1, 7):
        s = reconstruct(z, x=-.5, y=y, boundary_mode='cantilever_cp')
        np.testing.assert_array_equal(s['normal'], [0., 0., 1.])
        np.testing.assert_array_equal(s['position'], [0., y*Geometry().length, 0.])
        np.testing.assert_array_equal(connection(-.5, z, 1, boundary_mode='cantilever_cp', y=y), np.zeros((3, 3)))


def test_stage2_fixed_beam_intersection_and_drift_asymptotic():
    g = Geometry()
    z = [0., 1e-5, 0., 0.]
    state = forward(z, g=g, boundary_mode='cantilever_cp', ray_mode='space_fixed')
    assert state['intersection_residual'] < 1e-13
    rz = state['position'][2]/g.length
    assert abs(state['spot_drift'][0]-rz*np.tan(np.deg2rad(g.mount_deg))) < 2e-11
    # Incident lab horizontal location remains fixed, not material coordinates.
    lab = g.rotation@(state['position']/g.length)
    ref = g.rotation@np.array([.9, 0., 0.])
    np.testing.assert_allclose(lab[:2], ref[:2], atol=1e-13)


def test_stage2_total_fixed_beam_jacobian_below_1e8_error():
    z = np.array([.4, .08, -.002, .01])
    kw = dict(y=.04, boundary_mode='cantilever_cp', ray_mode='space_fixed')
    state = forward(z, sensitivity=True, **kw)
    h = 5e-6
    fd = np.column_stack([(forward(z+np.eye(4)[j]*h, **kw)['signal']
                           -forward(z-np.eye(4)[j]*h, **kw)['signal'])/(2*h) for j in range(4)])
    assert np.max(abs(state['jacobian']-fd)) < 1e-8
    assert np.max(abs((Geometry().rotation@state['dposition'])[:2])) < 1e-13


def test_stage2_uv_embedding_coordinate_derivatives_are_not_assumed_integrable():
    surface = CPTransport([.3, .07, -.002, .04], Geometry())
    x, y, h = -.46, .06, 1e-6  # deliberately inside root layer
    s = surface.evaluate(x, y)
    fd = np.column_stack([(surface.evaluate(x+h, y)['position']-surface.evaluate(x-h, y)['position'])/(2*h),
                          (surface.evaluate(x, y+h)['position']-surface.evaluate(x, y-h)['position'])/(2*h)])
    np.testing.assert_allclose(s['position_coordinate_derivatives'], fd, atol=1e-12, rtol=1e-7)
    assert s['coordinate_connection_defect'] > 1e-10
    assert compatibility(x, surface.z, boundary_mode='cantilever_cp', y=y)['connection_curvature_norm'] > 0


def test_stage2_tip_map_stiffness_torsion_and_source_bound():
    g = Geometry(); fn, fl, ft, h = 1e-7, 2e-8, 3e-8, 10e-6
    mapped = cantilever_loads(fn, fl, ft, h, g)
    a = np.deg2rad(g.mount_deg)
    assert mapped['P'] == pytest.approx(fn*np.sin(a)+fl*np.cos(a))
    assert mapped['Q_perp'] == pytest.approx(fn*np.cos(a)-fl*np.sin(a))
    assert mapped['M_tip_v'] == pytest.approx(h*mapped['P'])
    assert mapped['T_tip'] == pytest.approx(h*ft)
    assert mapped['z'][2] == pytest.approx(h/g.length*mapped['z'][0])
    assert 1-g.poisson**2 < gamma_b(g) < 1
    assert mapped['shear_twist_source_bound_N_per_m2'] > 0
    assert abs(root_layer_balance_residual(-.49, .08, mapped, g)['total_balance_residual']) > 0


def test_stage2_real_detector_aperture_and_saturation_flags():
    optical = Optics(waist=.0005, distance=.03, aperture_half_width=.001, roll_deg=3)
    s = forward([0., .025, 0, 0], optics=optical, boundary_mode='cantilever_cp')
    assert s['aperture_warning'] and s['saturation_warning']
    assert s['captured_power_fraction'] < .99


def test_stage2_fixed_normal_and_known_axial_constrained_force_inverse():
    g, op, h = Geometry(), Optics(), 10e-6
    truth = [2e-7, 3e-8, 4e-8]
    s = force_forward(truth[0], truth[2], fl=truth[1], g=g, optics=op)
    normal_fit = constrained_inverse(s['signal'], g, op, constraint='known_fn', known=truth[0], initial=(.2, .2))
    np.testing.assert_allclose([normal_fit['fl'], normal_fit['ft']], truth[1:], atol=1e-13)
    mapped = cantilever_loads(*truth, h, g)
    axial_fit = constrained_inverse(s['signal'], g, op, constraint='axial', known=mapped['P'], initial=(1., .2))
    np.testing.assert_allclose([axial_fit['fn'], axial_fit['fl'], axial_fit['ft']], truth, atol=1e-13)


def test_stage2_wedge_constraint_and_force_loop_signs():
    g, op = Geometry(), Optics()
    for sign in [-1, 1]:
        true = wedge_loads(1.5e-7, .3, 15., sign)
        s = force_forward(true['fn'], true['ft'], g=g, optics=op)
        fit = constrained_inverse(s['signal'], g, op, constraint='wedge', direction=sign,
                                  wedge_angle_deg=15., initial=(1., .2))
        np.testing.assert_allclose(fit['parameters'], [1.5, .3], atol=1e-7)
        assert true['friction']*sign > 0


def test_stage2_independent_plate_energy_gradient_and_hessian():
    p = PlateBenchmark(Geometry(), 2, 2)
    rng = np.random.default_rng(20261112)
    d, v = rng.normal(size=(2, p.ndof))*1e-7
    _, grad, hh = p.energy_gradient_hessian(d, p.zero, True)
    eps = 1e-4
    ep, gp = p.energy_gradient_hessian(d+eps*v, p.zero)
    em, gm = p.energy_gradient_hessian(d-eps*v, p.zero)
    assert (ep-em)/(2*eps) == pytest.approx(grad@v, rel=1e-7, abs=1e-12)
    np.testing.assert_allclose((gp-gm)/(2*eps), hh@v, rtol=2e-7, atol=1e-8)


def test_stage2_independent_plate_small_deformation_and_three_mesh_convergence():
    g = replace(Geometry(), poisson=0.)
    samples = []
    logs = []
    for nx, ny in [(4, 2), (8, 4), (16, 8)]:
        p = PlateBenchmark(g, nx, ny)
        sol = p.solve(1e-9, nonlinear=False)
        samples.append(sol.evaluate(.4, 0.)['position'][2])
        logs.append(sol.log[-1]['relative_residual'])
    assert abs(samples[2]-samples[1]) < abs(samples[1]-samples[0])
    assert max(logs) < 1e-7
    # Width-average obeys independent Euler-Bernoulli balance at nu=0.
    pts, wts = np.polynomial.legendre.leggauss(40)
    avg = sum(wt/2*sol.evaluate(.4, yy*g.width/(2*g.length))['slopes'][0] for yy, wt in zip(pts, wts))
    mapped = cantilever_loads(1e-9, 0, 0, 10e-6, g)
    expected = -(mapped['z'][1]*.9*1.1/2+mapped['z'][2]*.9)
    assert avg == pytest.approx(expected, rel=3e-6)
    np.testing.assert_allclose(sol.evaluate(-.5, .07)['normal'], [0, 0, 1], atol=0)


def test_stage2_nonlinear_plate_actual_equilibrium_and_fixed_ray():
    g = replace(Geometry(), thickness=.5e-6)
    p = PlateBenchmark(g, 6, 2)
    sol = p.solve(1e-7, ft=2e-8)
    assert sol.log[-1]['relative_residual'] < 2e-9
    state = sol.fixed_beam()
    assert state['intersection_residual'] < 1e-13
    assert np.isfinite(state['normal']).all()


def test_stage2_literal_cross_product_alternative_is_explicit_and_invertible():
    g, op, truth = Geometry(), Optics(), [1e-7, 2e-8, 3e-8]
    literal = cantilever_loads(*truth, 10e-6, g, moment_convention='cross_product')
    reference = tip_load_components(*truth, 10e-6, g)
    assert literal['M_tip_v'] == pytest.approx(reference['tip_moment_beam_Nm'][1])
    signal = force_forward(truth[0], truth[2], fl=truth[1], g=g,
                           moment_convention='cross_product')['signal']
    fit = constrained_inverse(signal, g, op, constraint='known_fn', known=truth[0],
                              moment_convention='cross_product', initial=(.1, .1))
    np.testing.assert_allclose([fit['fl'], fit['ft']], truth[1:], atol=1e-13)
