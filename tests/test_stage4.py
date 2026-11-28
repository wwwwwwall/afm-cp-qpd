"""Physical invariants and protocol isolation for stage-four studies."""
from pathlib import Path
from dataclasses import replace
import json
import builtins
import numpy as np
import pytest
from cpqpd.cp_qpd import Geometry,Optics,forward,cantilever_loads
from cpqpd.refined import Refinement,RefinedSurface,load_compliance
from cpqpd.compressed import CompressedCompliance,compress_linear
from cpqpd.evaluation import metrics


def analytic_calibration(path):
    coefficients=np.zeros((4,3,4,3));coefficients[1,2,0,0]=.03;coefficients[3,2,1,1]=.04;coefficients[2,1,0,0]=.02
    g=Geometry()
    data=dict(format='analytic_displacement_chebyshev_v1',degrees=[3,2],coefficients=coefficients.tolist(),
              metadata=dict(geometry=g.__dict__,tip_height=1e-5,input_load_basis=['p','qQ','qM','t_inf'],units={'displacement':'R/L'}))
    path.write_text(json.dumps(data));return data


def test_compression_refuses_nonlinear_or_nonzero_preload_source(tmp_path):
    source=tmp_path/'bad.npz'
    np.savez(source,metadata_json=json.dumps(dict(calibration='nonlinear_fitted',nonlinear_blind_data_used=True)))
    with pytest.raises(ValueError,match='LINEAR'):compress_linear(source,tmp_path/'output.json')
    assert not (tmp_path/'output.json').exists()


def test_online_compliance_needs_only_scalars_not_mesh(tmp_path,monkeypatch):
    path=tmp_path/'analytic.json';analytic_calibration(path)
    def deny_npz(*args,**kw):raise AssertionError('Online path accessed grid/plate state')
    monkeypatch.setattr(np,'load',deny_npz)
    import cpqpd.plate_benchmark
    monkeypatch.setattr(cpqpd.plate_benchmark.PlateBenchmark,'__init__',deny_npz)
    cfg=Refinement(compliance=str(path));state=forward([.02,.01,.001,.002],g=Geometry(),refinement=cfg,boundary_mode='cantilever_refined',sensitivity=True)
    assert np.isfinite(state['jacobian']).all()


def test_polynomial_derivatives_units_and_clamped_root(tmp_path):
    path=tmp_path/'analytic.json';analytic_calibration(path);model=CompressedCompliance(path)
    z=np.array([.02,.03,.001,.002]);x=.21;y=.04;h=1e-5
    dx=(model.at(x+h,y,z)-model.at(x-h,y,z))/(2*h)
    dy=(model.at(x,y+h,z)-model.at(x,y-h,z))/(2*h)
    np.testing.assert_allclose(model.at(x,y,z,dx=1),dx,atol=1e-12)
    np.testing.assert_allclose(model.at(x,y,z,dy=1),dy,atol=1e-12)
    for yy in [-.1,0,.1]:
        np.testing.assert_allclose(model.at(-.5,yy,z),0,atol=0)
        assert model.at(-.5,yy,z,dx=1)[2]==0
    g=Geometry();surface=RefinedSurface(z,g,Refinement(compliance=str(path)))
    for yy in [-.1,0,.1]:np.testing.assert_allclose(surface.evaluate(-.5,yy)['normal'],[0,0,1],atol=1e-13)


def test_compact_fixed_beam_total_jacobian(tmp_path):
    path=tmp_path/'analytic.json';analytic_calibration(path)
    cfg=Refinement(compliance=str(path));z=np.array([.02,.008,.0003,.0003]);op=Optics(waist=.0005,aperture_half_width=.0015,quadrant_gap=30e-6)
    kw=dict(g=Geometry(),optics=op,boundary_mode='cantilever_refined',ray_mode='space_fixed',refinement=cfg,y=.04)
    result=forward(z,sensitivity=True,**kw);h=1e-7
    fd=np.column_stack([(forward(z+np.eye(4)[j]*h,**kw)['signal']-forward(z-np.eye(4)[j]*h,**kw)['signal'])/(2*h) for j in range(4)])
    np.testing.assert_allclose(result['jacobian'],fd,rtol=2e-6,atol=1e-6)


def test_deployment_frozen_force_basis_and_strict_default(tmp_path):
    path=tmp_path/'analytic.json';analytic_calibration(path)
    g=Geometry();changed=replace(g,thickness=1.05*g.thickness);H=1.1e-5
    z=cantilever_loads(8e-8,0,2e-8,H,changed,1e-7)['z']
    with pytest.raises(ValueError,match='geometry'):RefinedSurface(z,changed,Refinement(compliance=str(path),tip_height=H))
    ref=RefinedSurface(z,changed,Refinement(compliance=str(path),tip_height=H,compliance_policy='frozen_reference'))
    expected=cantilever_loads(8e-8,0,2e-8,1e-5,g,1e-7)['z']
    np.testing.assert_allclose(ref.correction_transform@z,expected,rtol=1e-12,atol=1e-15)


def test_metrics_keep_failure_missing_and_rejected_estimates():
    rows=[dict(status='accepted',FN_N=1e-8,FT_N=2e-9,mu=.2,true_FN_N=1e-8,true_FT_N=1e-9,true_mu=.2,at_bounds=False,saturated=False,captured_power=.9,singular_min=.01),
          dict(status='failed',FN_N=None,FT_N=None,mu=None,true_FN_N=1e-8,true_FT_N=1e-9,true_mu=.2,at_bounds=False,saturated=True,captured_power=None,singular_min=None)]
    result=metrics(rows)
    assert result['attempted']==2 and result['failure_fraction']==.5
    assert result['FT_RMSE']==pytest.approx(1e-9)
    assert result['FT_unconditional_RMSE'] is None and result['FT_finite_estimates']==1
    assert result['mu_tolerance_fraction_all_attempts']==.5


def test_public_voltage_csv_roundtrip_and_force_metrics(tmp_path):
    """Vary local angle per row, reconstruct unknown friction, retain bad data."""
    from cpqpd.cli import analyze
    from cpqpd.cp_qpd import force_forward
    from cpqpd.cantilever import wedge_loads
    from cpqpd.evaluation import csv_write,csv_read
    g=Geometry();op=Optics();M=np.array([[.8,.03],[-.02,.9]]);offset=np.array([.02,-.01]);rows=[];truth=[]
    for i,(angle,direction) in enumerate([(15,1),(-15,-1)]):
        f=wedge_loads(82e-9,.31,angle,direction);truth.append(f)
        a=force_forward(f['fn'],f['ft'],g=g,optics=op,x=.4,y=0.,boundary_mode='cantilever_refined')
        voltage=np.linalg.solve(M,a['signal'])+offset
        rows.append(dict(id=str(i),V_vert=voltage[0],V_lat=voltage[1],direction=direction,wedge_angle_deg=angle))
    rows.append(dict(id='bad',V_vert=20.,V_lat=20.,direction=1,wedge_angle_deg=0))
    cfg=dict(geometry=g.__dict__,optics=op.__dict__,tip_height_m=1e-5,laser_x=.4,laser_y=0.,wedge_angle_deg=0.,
             voltage_offset_V=offset.tolist(),normalized_signal_per_volt=M.tolist(),signal_noise_std=[1e-5,1e-5],warm_start=True)
    # No friction/force guesses enter public CSV or configuration.
    config=tmp_path/'instrument.json';config.write_text(json.dumps(cfg));csv_write(tmp_path/'input.csv',rows)
    result=analyze(config,tmp_path/'input.csv',tmp_path/'output.csv');disk=csv_read(tmp_path/'output.csv')
    assert len(result)==len(disk)==3 and result[-1]['status']=='rejected'
    errors=[]
    for r,d,f in zip(result[:2],disk[:2],truth):
        assert r['status']=='reconstructed'
        np.testing.assert_allclose([float(d['FN_N']),float(d['FT_N'])],[f['fn'],f['ft']],atol=2e-13,rtol=0)
        assert float(d['mu'])==pytest.approx(.31,abs=2e-6)
        errors.append(dict(status='accepted',FN_N=float(d['FN_N']),FT_N=float(d['FT_N']),mu=float(d['mu']),
                           true_FN_N=f['fn'],true_FT_N=f['ft'],true_mu=.31,at_bounds=False,saturated=False))
    expected=np.sqrt(np.mean([(float(r['FT_N'])-f['ft'])**2 for r,f in zip(disk[:2],truth)]))
    assert metrics(errors)['FT_RMSE']==pytest.approx(expected,abs=1e-22)
