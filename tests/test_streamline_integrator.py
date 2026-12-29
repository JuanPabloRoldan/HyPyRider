import numpy as np
import pytest

from src.process_LE_points import extract_points_from_file
from src.streamline_integrator import StreamlineIntegrator

LE_FILE = "src/inputs/LeadingEdgeData_LeftSide.nmb"


def lower_surface(n_steps=50, on_shock=False):
    s = StreamlineIntegrator(gamma=1.2, M1=10.0, theta_s=np.radians(20), n_steps=n_steps)
    s.LE_points = extract_points_from_file(LE_FILE)
    if on_shock:
        # The file's fitted curve strays from the shock cone by up to 0.04 deg
        s.LE_points["X"] = np.hypot(s.LE_points["Y"], s.LE_points["Z"]) / np.tan(s.theta_s)
    s.create_lower_surface()
    return s


def stream_function_error(s):
    """
    Worst relative error in r along any streamline, against the exact result.

    Continuity in conical flow, 2 rho V_r sin(t) + d(rho V_theta sin(t))/dt = 0,
    makes r^2 rho V_theta sin(t) constant on a streamline. It involves the
    density, which the tracer never uses, so this is an independent check.
    """
    table = s.TM_tabulation
    worst = 0.0
    data = np.array(s.streamline_data)
    for i in np.unique(data[:, 3]):
        x, y, z = data[data[:, 3] == i, :3].T
        w = np.hypot(y, z)
        theta = np.arctan2(w, x)
        rho, V_theta = (np.interp(theta, table["Theta (radians)"], table[c]) for c in ("rho/rho0", "V_theta"))
        psi = (x**2 + w**2) * rho * V_theta * np.sin(theta)
        worst = max(worst, np.max(np.abs(np.sqrt(psi / psi[0]) - 1)))
    return worst


def test_streamlines_satisfy_exact_stream_function():
    assert stream_function_error(lower_surface(on_shock=True)) < 1e-5


def test_error_falls_at_fourth_order():
    coarse, fine = (stream_function_error(lower_surface(n, on_shock=True)) for n in (8, 16))
    assert coarse / fine > 2**3.5


def test_streamlines_end_on_the_base_without_a_jump():
    s = lower_surface()
    data = np.array(s.streamline_data)
    for i in np.unique(data[:, 3]):
        x, y, z = data[data[:, 3] == i, :3].T
        assert np.isclose(x[-1], s.ref_length, rtol=1e-12)
        if len(x) > 2:
            # Evenly spaced in ln(x) all the way: a snapped last point breaks this
            assert np.allclose(np.diff(np.log(x)), np.log(x[1] / x[0]), rtol=1e-6)
            assert np.all(np.diff(np.hypot(y, z)) > 0)


def test_leading_edge_off_the_shock_is_rejected():
    s = StreamlineIntegrator(gamma=1.2, M1=10.0, theta_s=np.radians(20))
    s.ref_length = 1.0
    with pytest.raises(ValueError):
        s.trace_streamline(0.5, -0.1, 0.0, streamline_id=0)
