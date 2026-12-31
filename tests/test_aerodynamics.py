from dataclasses import replace

import numpy as np
import pytest

from hypyrider.aerodynamics import FlightCondition, _mean_shear, analyze, viscosity
from hypyrider.conical_flow_analyzer import ConicalFlowAnalyzer
from hypyrider.heating import heating
from hypyrider.leading_edge import leading_edge_from_planform
from hypyrider.oblique_shock_solver import ObliqueShockSolver
from hypyrider.off_design_flow import OffDesignFlow
from hypyrider.waverider_geometry import build_lower_surface

M, GAMMA, THETA_S = 8.0, 1.4, np.radians(14)
CONDITION = FlightCondition.at_altitude(M, 30000)


def surface(n=41, n_steps=40):
    z = np.linspace(0, 2, n)
    return build_lower_surface(M, GAMMA, THETA_S, leading_edge_from_planform(-1 - 0.1 * z**2, z, THETA_S), n_steps)


def base_polar(s):
    """Radius and azimuth of the lower surface in the base plane, and the shock radius there."""
    x, y, z = s.grid[:, -1].T
    return x[0], np.hypot(y, z), np.arctan2(z, -y), x[0] * np.tan(THETA_S)


def test_pressure_forces_match_the_momentum_of_the_flow_leaving():
    """
    The same forces from a control volume bounded by the body, the shock and
    the base plane. It uses only the flow between body and shock at the base,
    and never sees the surface pressure.
    """
    s = surface()
    x, r_body, azimuth, r_shock = base_polar(s)
    f = np.linspace(0, 1, 201)[:, None]
    r = r_body + f * (r_shock - r_body)
    theta = np.arctan2(r, x)
    t = s.flow_table

    def at(column):
        return np.interp(theta, t["Theta (radians)"], t[column])

    shock = ObliqueShockSolver(GAMMA).calculate_post_shock_conditions(M, THETA_S)
    p = shock["P2_P1"] * at("P/P0") / t["P/P0"].iloc[-1]                 # over p_inf
    rho = GAMMA * shock["rho2_rho1"] * at("rho/rho0") / t["rho/rho0"].iloc[-1]  # over p_inf / a_inf^2
    v_max = np.sqrt(M**2 + 2 / (GAMMA - 1))                              # over a_inf
    u = v_max * (at("V_r") * np.cos(theta) - at("V_theta") * np.sin(theta))
    w = v_max * (at("V_r") * np.sin(theta) + at("V_theta") * np.cos(theta))

    def over_base(value):
        across = np.trapezoid(value * r, r, axis=0)
        return 2 * np.trapezoid(across, azimuth)

    drag = over_base(rho * u * (M - u) - (p - 1))
    lift = over_base(rho * u * w * np.cos(azimuth))
    q = 0.5 * GAMMA * M**2

    # A huge pressure means a huge Reynolds number, so next to no friction
    result = analyze(s, FlightCondition(M, 1e12, 200.0, transition_reynolds=np.inf))
    assert np.isclose(result["CD"] * q * result["planform_area"], drag, rtol=2e-3)
    assert np.isclose(result["CL"] * q * result["planform_area"], lift, rtol=2e-3)


def test_volume_matches_cross_sections():
    s = surface(161, 160)
    x, y, z = np.moveaxis(s.grid, -1, 0)
    cuts = np.linspace(x.min(), x.max(), 401)
    areas = []
    for cut in cuts:
        inside = np.flatnonzero(x[:, 0] <= cut)
        y_low, z_low = (np.array([np.interp(cut, x[i], v[i]) for i in inside]) for v in (y, z))
        y_loop, z_loop = np.append(y_low, y[inside[::-1], 0]), np.append(z_low, z[inside[::-1], 0])
        areas.append(0.5 * abs(y_loop @ np.roll(z_loop, 1) - z_loop @ np.roll(y_loop, 1)))
    assert np.isclose(analyze(s, CONDITION)["volume"], 2 * np.trapezoid(areas, cuts), rtol=2e-3)


def test_planform_area_and_span():
    z = np.linspace(0, 2, 41)
    s = build_lower_surface(M, GAMMA, THETA_S, leading_edge_from_planform(-1 + 0 * z, z, THETA_S), 20)
    size = analyze(s, CONDITION)
    x = s.grid[:, 0, 0]
    assert np.isclose(size["planform_area"], 2 * np.trapezoid(x[-1] - x, z), rtol=1e-12)
    assert size["span"] == 4


def test_low_speed_friction_reduces_to_blasius_and_the_one_fifth_power_law():
    T, L = 288.15, 1.0
    for transition, law in ((np.inf, lambda Re: 1.328 / Re**0.5), (0.0, lambda Re: 0.074 / Re**0.2)):
        c = FlightCondition(0.1, 101325.0, T, T_wall=T, transition_reynolds=transition)
        u = 0.1 * np.sqrt(1.4 * 287.053 * T)
        Re = 101325 / (287.053 * T) * u * L / viscosity(T)
        assert np.isclose(_mean_shear(0.0, L, c.p, T, c.M, c) / c.dynamic_pressure, law(Re), rtol=1e-3)


def test_transition_lies_between_laminar_and_turbulent():
    s = surface()
    CD = [analyze(s, FlightCondition.at_altitude(M, 30000, transition_reynolds=Re))["CD_friction"]
          for Re in (np.inf, 5e6, 0)]
    assert CD[0] < CD[1] < CD[2]


def test_leading_edge_must_reach_the_centreline():
    z = np.linspace(0.5, 2, 9)
    s = build_lower_surface(M, GAMMA, THETA_S, leading_edge_from_planform(-1 + 0 * z, z, THETA_S), 5)
    with pytest.raises(ValueError):
        analyze(s, CONDITION)


@pytest.mark.parametrize("theta_s_deg", [10, 20])
def test_shock_angle_inverts_the_cone_solution(theta_s_deg):
    analyzer = ConicalFlowAnalyzer(10, 1.4)
    theta_c = analyzer.solve_taylor_maccoll(np.radians(theta_s_deg))[0]
    assert np.isclose(np.degrees(analyzer.shock_angle(theta_c)), theta_s_deg, atol=1e-4)


def test_base_drag_against_published_waverider():
    """
    AIAA 93-2921 (Cockrell), Table 2: at Mach 4 the drag coefficient of a
    waverider is 0.0074 higher with a vacuum on the base than with freestream
    pressure. Its base is 0.1580 / 1.894 of the planform (NASA-TM-109739, Table 2.3).
    """
    s = surface()
    vacuum, usual = (analyze(s, replace(CONDITION, base_pressure_ratio=ratio)) for ratio in (0.0, 1.0))
    assert usual["CD_base"] == 0
    assert np.isclose(vacuum["CD"] - usual["CD"], vacuum["CD_base"])
    assert np.isclose(vacuum["CL"], usual["CL"])
    per_area = vacuum["CD_base"] * vacuum["planform_area"] / vacuum["base_area"]
    assert np.isclose(per_area * (M / 4)**2 * 0.1580 / 1.894, 0.0074, rtol=0.02)


@pytest.mark.parametrize("mach, measured", [(5.98, -0.032), (5.98, -0.0255), (4.0, -0.075), (5.0, -0.05)])
def test_base_pressure_estimate_against_measurements(mach, measured):
    """
    Turbulent base pressure coefficients: a body of revolution and a
    two-dimensional body in a Mach 6 tunnel (NASA TN D-2761, Fig. 14) and the
    fin of the X-15 in flight (NASA TN D-6348, Fig. 8), all read from plots.
    The estimate is within 25%.
    """
    s = surface()
    result = analyze(s, replace(CONDITION, base_pressure_ratio=1 - GAMMA / 2))
    Cp = -result["CD_base"] * result["planform_area"] / result["base_area"] * (M / mach)**2
    assert np.isclose(Cp, -1 / mach**2)
    assert np.isclose(Cp, measured, rtol=0.25)


@pytest.mark.parametrize("evaluate", [analyze, heating])
def test_surface_condition_and_flow_must_belong_together(evaluate):
    """Without these checks a surface for Mach 8 gives plausible but wrong numbers at Mach 5 or for another gas."""
    theta_s, other = np.radians(12), np.radians(14)
    z = np.linspace(0, 1.5, 12)
    surface = build_lower_surface(8.0, 1.4, theta_s, leading_edge_from_planform(-1 - 0.1 * z**2, z, theta_s), 10)
    right, slower = FlightCondition.at_altitude(8.0, 3e4), FlightCondition.at_altitude(5.0, 3e4)
    flow = OffDesignFlow(8.0, 1.4, theta_s)
    evaluate(surface, right)
    evaluate(surface, slower, flow=flow)
    with pytest.raises(ValueError, match="built for Mach 8, not 5"):
        evaluate(surface, slower)
    for given in (None, flow):
        with pytest.raises(ValueError, match="gamma"):
            evaluate(surface, FlightCondition.at_altitude(8.0, 3e4, gamma=1.2), flow=given)
    for wrong in (OffDesignFlow(6.0, 1.4, theta_s), OffDesignFlow(8.0, 1.4, other)):
        with pytest.raises(ValueError, match="not that of this surface"):
            evaluate(surface, right, flow=wrong)
