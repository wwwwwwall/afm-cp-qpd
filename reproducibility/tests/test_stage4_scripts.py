"""Unit tests for helpers inside the stage-four research scripts (not the library)."""
import json
import numpy as np
from cpqpd.cp_qpd import Geometry
from cpqpd.refined import Refinement,RefinedSurface


def analytic_calibration(path):
    coefficients=np.zeros((4,3,4,3));coefficients[1,2,0,0]=.03;coefficients[3,2,1,1]=.04;coefficients[2,1,0,0]=.02
    g=Geometry()
    data=dict(format='analytic_displacement_chebyshev_v1',degrees=[3,2],coefficients=coefficients.tolist(),
              metadata=dict(geometry=g.__dict__,tip_height=1e-5,input_load_basis=['p','qQ','qM','t_inf'],units={'displacement':'R/L'}))
    path.write_text(json.dumps(data));return data


def test_reduced_field_twist_rate_units(tmp_path):
    path=tmp_path/'analytic.json';analytic_calibration(path)
    z=np.array([.02,.03,.001,.002]);h=1e-5
    g=Geometry();surface=RefinedSurface(z,g,Refinement(compliance=str(path)))
    # s=ell/L, hence dphi/dell=(1/L)dphi/ds. Never divide by L twice.
    from stage4_fields import reduced_field
    f0=reduced_field(surface,.6,g);a=reduced_field(surface,.6+h,g);b=reduced_field(surface,.6-h,g)
    np.testing.assert_allclose(f0['twist_rate_per_m'],(a['phi_edge_rad']-b['phi_edge_rad'])/(2*h*g.length),rtol=1e-7)


def test_continuous_profile_and_colored_noise_registration():
    from stage4_scan import profile,colored_noise
    x=np.array([-3.,0.,3.]);np.testing.assert_allclose(profile(x),[15,0,-15],atol=1e-8)
    w,d=colored_noise(42,.02,17)
    np.testing.assert_allclose(d.mean(axis=0),0,atol=1e-18)
    np.testing.assert_allclose(np.sqrt((d*d).mean(axis=0)),3e-5,rtol=1e-14)
    assert not np.array_equal(w,d)
