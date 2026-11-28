"""Independent numerical integrals, physical signs and refined shape tests."""
from dataclasses import replace
import numpy as np
import pytest
from scipy.integrate import quad
from cpqpd.cp_qpd import (Geometry, Optics, quadrant_response, forward, force_forward,
                        cantilever_loads, tip_load_components)
from cpqpd.refined import Refinement, RefinedSurface, root_profile
from cpqpd.cantilever import torsion_decay, constrained_inverse


@pytest.mark.parametrize('gap', [0., 20e-6, 100e-6])
def test_finite_quadrant_currents_against_independent_adaptive_integration(gap):
    xy, w, a = np.array([.0008, -.0003]), .0005, .001
    op = Optics(waist=w, aperture_half_width=a, quadrant_gap=gap)
    s = quadrant_response(xy, op)
    power = []
    for x in xy:
        def density(u):
            return np.sqrt(2/np.pi)/w*np.exp(-2*(u-x)**2/w**2)
        power.append([quad(density, -a, -gap/2, epsabs=1e-13)[0],
                      quad(density, gap/2, a, epsabs=1e-13)[0]])
    currents = np.outer(*power)
    np.testing.assert_allclose(s['quadrant_currents'], currents, atol=2e-14)
    expected = [(v[1]-v[0])/sum(v) for v in power]
    np.testing.assert_allclose(s['signal'], expected, atol=2e-14)
    assert s['captured_power_fraction'] == pytest.approx(currents.sum(), abs=2e-14)


def test_finite_qpd_derivative_and_infinite_aperture_limit():
    from scipy.special import erf
    xy = np.array([.0006, -.0001]); op = Optics(waist=.0005, aperture_half_width=.001, quadrant_gap=30e-6)
    s = quadrant_response(xy, op)
    h = 1e-8
    fd = np.array([(quadrant_response(xy+np.eye(2)[j]*h, op)['signal'][j]-
                    quadrant_response(xy-np.eye(2)[j]*h, op)['signal'][j])/(2*h) for j in range(2)])
    np.testing.assert_allclose(s['centroid_derivative'], fd, rtol=5e-8, atol=1e-6)
    inf = quadrant_response(xy, Optics(waist=.0005))
    np.testing.assert_allclose(inf['signal'], erf(np.sqrt(2)*xy/.0005), atol=1e-15)


def test_finite_qpd_dark_detector_and_invalid_gap_are_rejected():
    with pytest.raises(ValueError, match='captured power'):
        quadrant_response([.01, 0], Optics(waist=.0005, aperture_half_width=.001))
    with pytest.raises(ValueError):
        Optics(aperture_half_width=.001, quadrant_gap=.002)


def test_single_physical_sign_and_tip_virtual_work():
    g = Geometry(); h=10e-6
    m = cantilever_loads(1e-7, 2e-8, 3e-8, h, g)
    f = tip_load_components(1e-7, 2e-8, 3e-8, h, g)
    assert m['M_tip_v'] == pytest.approx(f['tip_moment_beam_Nm'][1])
    assert m['M_tip_v'] > 0 and m['T_tip'] > 0
    with pytest.raises(ValueError, match='right-handed'):
        cantilever_loads(1e-7, 0, 0, h, g, moment_convention='specified')
    # A positive v-axis moment drives a negative slope, theta_v=-w_x>0.
    s = forward([0., 0., 1e-5, 0.], boundary_mode='cantilever_cp')
    assert s['position'][2] < 0 and s['normal'][0] > 0


def test_root_smoothness_and_compliance_deficit():
    lam = torsion_decay(Geometry())
    f, fp, fpp, fppp, phi = root_profile(0., lam)
    np.testing.assert_allclose([f, fp, fpp, fppp, phi], 0, atol=1e-9)
    integral = quad(lambda s: 1-root_profile(s, lam)[0], 0, 5, epsabs=1e-12)[0]
    assert integral == pytest.approx(1/lam, rel=1e-10)
    old = root_profile(0, lam, 'exponential')
    assert old[3] == pytest.approx(lam**3)  # sign correction to objective prose


def test_anticlastic_shape_is_geometrically_compatible_and_clamped():
    g=Geometry(); z=[.1, .02, .001, .003]
    surface=RefinedSurface(z,g)
    for y in [-.1,0,.1]:
        s=surface.evaluate(-.5,y)
        np.testing.assert_allclose(s['position'], [0,g.length*y,0], atol=1e-18)
        np.testing.assert_allclose(s['normal'], [0,0,1], atol=1e-13)
    s=surface.evaluate(.25,.05)
    np.testing.assert_allclose(s['normal']@s['surface_tangents'],0,atol=1e-13)
    raw=surface._raw(.25,.05,surface.z,surface.ode)
    # Transverse anticlastic curvature is positive when longitudinal is negative.
    bvv=np.dot(raw['hessian'][2], raw['normal']).real
    assert bvv>0


def test_refined_fixed_beam_total_jacobian_and_geometric_normal():
    z=np.array([.2,.06,.002,.002])
    kw=dict(y=.04,boundary_mode='cantilever_refined',ray_mode='space_fixed')
    s=forward(z,sensitivity=True,**kw)
    h=2e-6
    fd=np.column_stack([(forward(z+np.eye(4)[j]*h,**kw)['signal']-forward(z-np.eye(4)[j]*h,**kw)['signal'])/(2*h) for j in range(4)])
    assert np.max(abs(fd-s['jacobian'])) < 1e-8
    assert s['intersection_residual'] < 1e-13
    np.testing.assert_allclose(s['normal'],s['embedding_geometric_normal'],atol=0)


def test_small_spot_finite_qpd_total_jacobian():
    z=np.array([.01,.003,.0001,.0001])
    op=Optics(waist=.0005, aperture_half_width=.0015, quadrant_gap=30e-6,roll_deg=3.)
    kw=dict(optics=op,y=.04,boundary_mode='cantilever_refined',ray_mode='space_fixed')
    s=forward(z,sensitivity=True,**kw)
    h=1e-7
    fd=np.column_stack([(forward(z+np.eye(4)[j]*h,**kw)['signal']-forward(z-np.eye(4)[j]*h,**kw)['signal'])/(2*h) for j in range(4)])
    np.testing.assert_allclose(s['jacobian'],fd,rtol=2e-7,atol=1e-6)
    assert s['captured_power_fraction']> .85
    assert s['aperture_warning']  # the actual dead stripes remove sum current


def test_geometric_shear_torsion_moment_is_projected_on_local_tangent():
    g=replace(Geometry(),thickness=.3e-6)
    z=cantilever_loads(1e-7,0,3e-8,10e-6,g,.1e-6)['z']
    coupled=RefinedSurface(z,g,Refinement())
    uncoupled=RefinedSurface(z,g,Refinement(shear_torsion_coupling=False))
    # A bent beam's lateral force carries a moment even without changing H.
    assert abs(coupled.evaluate(.4,0)['normal'][1]) > abs(uncoupled.evaluate(.4,0)['normal'][1])
    theta, rx, rz=coupled.ode[0].sol(.5)
    lever=(1+(rz-coupled.ode[2])/(10e-6/g.length))*np.cos(theta)-(coupled.ode[3]-rx)/(10e-6/g.length)*np.sin(theta)
    assert lever == pytest.approx(np.cos(theta),abs=1e-14)


def test_measured_csv_adapter_calibration_and_saturated_row_rejection(tmp_path):
    import json,csv
    from cpqpd.cli import analyze
    from cpqpd.cantilever import wedge_loads
    g=Geometry();op=Optics(waist=.0005,aperture_half_width=.0015,quadrant_gap=30e-6,roll_deg=3)
    cfg=dict(geometry=g.__dict__,optics=op.__dict__,tip_height_m=10e-6,laser_x=.4,laser_y=.04,
             wedge_angle_deg=15,voltage_offset_V=[.02,-.01],
             normalized_signal_per_volt=[[.8,.03],[-.02,.9]],signal_noise_std=1e-5)
    conf=tmp_path/'instrument.json';conf.write_text(json.dumps(cfg))
    forces=wedge_loads(8e-8,.25,15,1)
    obs=force_forward(forces['fn'],forces['ft'],g=g,optics=op,boundary_mode='cantilever_refined')['signal']
    voltage=np.linalg.solve(cfg['normalized_signal_per_volt'],obs)+cfg['voltage_offset_V']
    inp=tmp_path/'measurement.csv'
    with inp.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['V_vert','V_lat','direction'])
        writer.writerow([*voltage,1]);writer.writerow([10,10,1])
    result=analyze(conf,inp,tmp_path/'recovered.csv')
    assert result[0]['status']=='reconstructed'
    assert result[0]['mu']==pytest.approx(.25,abs=1e-7)
    assert result[1]['status']=='rejected'


def test_calibrated_correction_geometry_guard_and_root_clamp(tmp_path):
    from cpqpd.refined import calibrate_compliance
    g=Geometry();path=tmp_path/'linear.npz'
    metadata=calibrate_compliance(path,g,nx=4,ny=2)
    assert not metadata['nonlinear_blind_data_used']
    cfg=Refinement(compliance=str(path))
    surface=RefinedSurface([.01,.003,.0001,.0001],g,cfg,sensitivity=True)
    for y in [-.1,0,.1]:
        state=surface.evaluate(-.5,y)
        np.testing.assert_allclose(state['normal'],[0,0,1],atol=1e-12)
    with pytest.raises(ValueError,match='geometry'):
        RefinedSurface([0,0,0,0],replace(g,thickness=.3e-6),cfg)
