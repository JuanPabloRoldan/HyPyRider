import numpy as np
import pytest

from hypyrider.aerodynamics import FlightCondition, viscosity
from hypyrider.atmosphere import R_AIR
from hypyrider.optimizer import leading_edge_from_shape, optimize_waverider

QUICK = {"n_points": 17, "n_steps": 12, "max_iterations": 200}
START = (0.5, 0.7, 0.03, 0.04, 0.03)


def test_leading_edge_from_shape():
    theta_s = np.radians(15)
    points, broken = leading_edge_from_shape(START, theta_s, length=10.0)
    assert broken == 0
    assert np.isclose(np.ptp(points[:, 0]), 10)
    assert np.isclose(points[-1, 0], 20)  # a nose halfway to the shock puts the base at twice the length
    assert np.allclose(np.hypot(points[:, 1], points[:, 2]), points[:, 0] * np.tan(theta_s))
    assert np.isclose(np.arctan2(points[-1, 2], -points[-1, 1]), 0.7)


@pytest.mark.parametrize("shape", [
    (1.2, 0.7, 0, 0, 0), (0.5, 0, 0, 0, 0), (0.5, 0.7, -0.6, 0, 0), (0.5, 0.7, 0.6, 0, 0)])
def test_shapes_that_cannot_be_built_are_flagged(shape):
    assert leading_edge_from_shape(shape, np.radians(15), 10.0)[1] > 0


def cockrell_condition():
    """Mach 4, 2e6 per foot, wall at 585 R, fully turbulent (NASA-TM-109739, section 2.3).

    The stagnation temperature is not given there; 610 R is assumed. It only
    enters through the viscosity law and the wall temperature ratio.
    """
    T = 610 / 1.8 / (1 + 0.2 * 4**2)
    rho = 2e6 / 0.3048 * viscosity(T) / (4 * np.sqrt(1.4 * R_AIR * T))
    return FlightCondition(4.0, rho * R_AIR * T, T, T_wall=585 / 1.8)


def test_against_published_mach_4_waverider():
    """
    NASA-TM-109739: 24 in long, cut from a 48 in long 8.1 deg cone, with a
    volumetric efficiency of 0.112 and span-to-length of 0.824 (Table 2.1).
    CFD on that shape at zero incidence, read from Fig. 5.14, gives CL = 0.040
    and L/D = 5.45. The design code of the time predicted 6.86. The exact
    leading edge is not published, so this optimizes under the same limits.
    """
    best = optimize_waverider(cockrell_condition(), np.radians(8.1), 0.6096, starts=[START], **QUICK, limits={
        "nose": (0.4995, 0.5005), "volumetric_efficiency": (0.112, None), "span_to_length": (None, 0.824)})
    assert best.performance["volumetric_efficiency"] > 0.1118
    assert np.isclose(best.performance["L_D"], 5.45, rtol=0.1)
    assert np.isclose(best.performance["CL"], 0.040, rtol=0.1)


def test_a_limit_is_respected_and_costs_performance():
    condition = FlightCondition.at_altitude(8.0, 30000)
    free = optimize_waverider(condition, np.radians(7), 10.0, starts=[START], **QUICK)
    bulky = optimize_waverider(condition, np.radians(7), 10.0, starts=[START], **QUICK,
                               limits={"volumetric_efficiency": (0.2, None)})
    assert free.performance["volumetric_efficiency"] < 0.2
    assert bulky.performance["volumetric_efficiency"] > 0.1998
    assert bulky.performance["L_D"] < free.performance["L_D"]


def test_impossible_limits_raise():
    with pytest.raises(RuntimeError):
        optimize_waverider(FlightCondition.at_altitude(8.0, 30000), np.radians(7), 10.0, starts=[START], **QUICK,
                           limits={"volumetric_efficiency": (0.9, None)})


def test_expansion_upper_surface_is_worth_having_for_the_same_bulk():
    condition = FlightCondition.at_altitude(8.0, 30000)
    limits = {"volumetric_efficiency": (0.15, None), "span_to_length": (None, 0.8)}
    straight, expansion = (optimize_waverider(condition, np.radians(7), 10.0, starts=[START], **QUICK, limits=limits,
                                              expansion=on) for on in (False, True))
    assert expansion.shape[5] > 0.1
    assert expansion.performance["volumetric_efficiency"] > 0.1498
    assert expansion.performance["L_D"] > straight.performance["L_D"]
    assert np.allclose(expansion.surface.upper.grid[:, 0], expansion.surface.grid[:, 0])


def test_expansion_with_a_blunt_edge():
    condition = FlightCondition.at_altitude(8.0, 30000)
    best = optimize_waverider(condition, np.radians(7), 10.0, starts=[START], **QUICK, edge_radius=0.005,
                              expansion=True,
                              limits={"volumetric_efficiency": (0.15, None), "span_to_length": (None, 0.8)})
    assert best.surface.edge is not None and best.surface.upper is not None
    assert best.performance["CD_edge"] > 0
    assert best.performance["volumetric_efficiency"] > 0.1498
