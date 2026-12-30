"""
The optimizer against published waveriders from other codes, and against an
independent global search. The other codes use the same theory (cone flow and
reference temperature skin friction), so this checks the implementation, not
the theory.
"""
import dataclasses

import numpy as np
import pytest
from scipy.optimize import differential_evolution

from hypyrider.aerodynamics import FlightCondition, analyze
from hypyrider.atmosphere import R_AIR
from hypyrider.blunt_leading_edge import blunt_leading_edge
from hypyrider.conical_flow_analyzer import ConicalFlowAnalyzer
from hypyrider.heating import edge_heating, heating
from hypyrider.optimizer import leading_edge_from_shape, optimize_waverider
from hypyrider.waverider_geometry import LowerSurface, trace_streamlines

STARTS = [(0.5, 0.7, 0.03, 0.04, 0.03), (0.7, 0.4, 0.03, 0.04, 0.03), (0.6, 0.4, 0, 0, 0)]
QUICK = {"n_points": 17, "n_steps": 12, "max_iterations": 300}


def near(value, tolerance):
    return value * (1 - tolerance), value * (1 + tolerance)


@pytest.mark.parametrize("M, altitude, cone, planform, base, volume, CL, CD, L_D", [
    (15, 50e3, 5.4, 1256.0, 91.92, 2216.36, 0.0178, 0.0019, 9.23),
    (25, 50e3, 5.0, 1186.43, 88.82, 2203.88, 0.0153, 0.00167, 9.15),
    (15, 60e3, 6.5, 1690.93, 156.45, 3937.48, 0.0256, 0.00358, 7.16),
    (25, 60e3, 6.5, 1412.4, 140.49, 3315.32, 0.0255, 0.00367, 6.96),
])
def test_against_published_sharp_waveriders(M, altitude, cone, planform, base, volume, CL, CD, L_D):
    """
    NASA CR-189587, Tables B.2 to B.5, columns without viscous interaction:
    60 m long, sharp, laminar, wall at 0.33 of the adiabatic wall temperature
    (a laminar recovery factor of 0.84 is assumed here). The leading edges are
    not published, so this finds the best one of the same size.
    """
    T = FlightCondition.at_altitude(M, altitude).T
    condition = FlightCondition.at_altitude(M, altitude, T_wall=0.33 * T * (1 + 0.2 * 0.84 * M**2),
                                            transition_reynolds=np.inf)
    ours = optimize_waverider(condition, np.radians(cone), 60.0, starts=STARTS, **QUICK, limits={
        "planform_area": near(planform, 0.01), "base_area": near(base, 0.01), "volume": near(volume, 0.01),
    }).performance
    assert np.isclose(ours["CL"], CL, rtol=0.03)
    assert np.isclose(ours["CD"], CD, rtol=0.05)
    assert np.isclose(ours["L_D"], L_D, rtol=0.05)


# Mach, dynamic pressure (atm), speed (m/s), base height and semi-span over
# length, volume (m^3), leading-edge, pressure and friction drag (x 1000), L/D, and a uniform wall
# temperature (K) from the ranges in the text of the report. Then, on the leading edge, the largest
# attachment-line Reynolds number, the largest heat flux (kW/m^2) and the wall temperature (K) there
BLUNT = [
    (5, 0.196, 1529, 0.077, 0.34, 1669, 0.19, 2.6, 2.1, 7.4, 850, 272, 73.1, 1127),
    (10, 0.199, 3243, 0.106, 0.22, 1845, 0.24, 4.0, 2.0, 5.8, 1250, 223, 842.9, 1900),
    (15, 0.203, 5047, 0.116, 0.19, 1685, 0.27, 4.5, 1.6, 5.7, 1550, 154, 2314.1, 1900),
    (20, 0.206, 6744, 0.119, 0.19, 1850, 0.23, 4.6, 1.4, 5.8, 1850, 118, 5067.4, 1900),
    (5, 0.998, 1475, 0.075, 0.35, 1685, 0.20, 2.5, 1.4, 8.7, 850, 623, 84.1, 1167),
    (10, 0.990, 3024, 0.105, 0.23, 1931, 0.26, 4.0, 1.4, 6.4, 1250, 538, 1500.2, 1900),
    (15, 0.998, 4699, 0.117, 0.15, 1389, 0.19, 4.5, 1.4, 6.0, 1550, 304, 5233.8, 1900),
    (20, 1.007, 6423, 0.120, 0.13, 1093, 0.25, 4.6, 1.4, 5.9, 1850, 250, 9545.7, 1900),
]


def carved_radius(surface, smallest):
    """
    Edge radius along the span from the carving law of NASA CR-189586, Eq. (1)
    with C(0) = 50%, C(1) = 2% and m = 0.9. Half the thickness at the carving
    distance is the radius, which may not grow toward the wingtip.
    """
    grid = surface.grid
    chord = np.maximum(grid[0, -1, 0] - grid[:, 0, 0], 0)
    b = 0.02 / 0.48
    distance = 0.5 * b / ((chord / chord[0])**0.9 + b) * chord
    thickness = [line[0, 1] - np.interp(line[0, 0] + d, line[:, 0], line[:, 1]) for line, d in zip(grid, distance)]
    return np.maximum(np.maximum.accumulate(0.5 * np.array(thickness)[::-1])[::-1], smallest)


@pytest.mark.parametrize("M, q, speed, base, semi_span, volume, CD_edge, CD_pressure, CD_friction, L_D, T_wall, "
                         "R_attachment, q_edge, T_edge", BLUNT)
def test_against_published_blunt_waveriders(M, q, speed, base, semi_span, volume, CD_edge, CD_pressure, CD_friction,
                                            L_D, T_wall, R_attachment, q_edge, T_edge):
    """
    NASA CR-189586, Tables 1 to 6: 60 m long, 7.5 deg cone, blunted as
    in the report. The leading edges are not published, so this blunts the
    best sharp waverider of the same size. The transition front is not
    tabulated, so the friction must lie between our laminar and turbulent
    values.
    """
    T = (speed / M)**2 / (1.4 * R_AIR)
    turbulent = FlightCondition(M, q * 101325 / (0.7 * M**2), T, T_wall=T_wall)
    sharp = optimize_waverider(turbulent, np.radians(7.5), 60.0, starts=STARTS, **QUICK, limits={
        "thickness": near(base * 60, 0.01), "span_to_length": near(2 * semi_span, 0.01),
        "volume": near(volume, 0.02)}).surface
    blunt = blunt_leading_edge(sharp, carved_radius(sharp, 0.001 if M == 5 else 0.010))
    ours = analyze(blunt, turbulent)
    laminar = analyze(blunt, dataclasses.replace(turbulent, transition_reynolds=np.inf))

    assert np.isclose(ours["CL"], L_D * (CD_pressure + CD_friction) / 1000, rtol=0.05)
    assert np.isclose(1000 * ours["CD_pressure"], CD_pressure, rtol=0.1)
    assert 0.6 < 1000 * ours["CD_edge"] / CD_edge < 1.7
    assert laminar["CD_friction"] < CD_friction / 1000 < 1.1 * ours["CD_friction"]
    if q > 0.9 and M <= 10:  # the leading edge, and so nearly all of the surface, is turbulent
        assert np.isclose(ours["L_D"], L_D, rtol=0.1)

    hot = dataclasses.replace(turbulent, T_wall=T_edge)
    assert np.isclose(edge_heating(blunt, hot)["R_attachment"].max(), R_attachment, rtol=0.2)
    # The report's nose lies between a cylinder and a sphere (a factor of 1.41); ours is a sphere
    nose = heating(blunt, hot).iloc[-1]
    q_nose = nose["CH0_kg_m2_s"] * (nose["h_r_J_kg"] - 3.5 * R_AIR * (T_edge - 298.15)) / 1000
    assert 0.95 < q_nose / q_edge < 1.41


def test_different_starts_and_a_global_search_agree():
    """With the size limited, the simplex and differential evolution find the same waverider."""
    condition, cone, length = FlightCondition.at_altitude(8.0, 30000), np.radians(7), 10.0
    lowest_efficiency, widest = 0.18, 0.6
    runs = [optimize_waverider(condition, cone, length, starts=[start], **QUICK, limits={
        "volumetric_efficiency": (lowest_efficiency, None), "span_to_length": (None, widest)})
        for start in [(0.3, 0.7, 0, 0, 0), (0.5, 0.5, 0, 0, 0), (0.15, 0.9, 0, 0, 0)]]

    analyzer = ConicalFlowAnalyzer(condition.M, condition.gamma)
    theta_s = analyzer.shock_angle(cone)
    flow_table = analyzer.tabulate_tm_shock_to_cone(theta_s)

    def cost(shape):
        points, broken = leading_edge_from_shape(shape, theta_s, length, QUICK["n_points"])
        if broken:
            return 1000 * (1 + broken)
        result = analyze(LowerSurface(trace_streamlines(flow_table, points, QUICK["n_steps"]), flow_table), condition)
        excess = (max(1 - result["volumetric_efficiency"] / lowest_efficiency, 0)
                  + max(result["span"] / length / widest - 1, 0))
        return -result["L_D"] * (1 - 100 * excess)

    search = differential_evolution(cost, [(0.02, 0.95), (0.05, 1.5)] + 3 * [(-0.3, 0.3)],
                                    popsize=10, maxiter=60, seed=0, polish=False)
    for run in runs:
        assert np.isclose(run.performance["L_D"], -search.fun, rtol=0.005)
        assert np.isclose(run.performance["span"], runs[0].performance["span"], rtol=0.1)
