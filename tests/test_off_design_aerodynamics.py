"""Lift and drag away from the design point, and shapes optimized for a whole flight."""
import numpy as np
import pytest
from test_optimizer import QUICK, START, cockrell_condition

from hypyrider.aerodynamics import FlightCondition, analyze, trim, viscosity
from hypyrider.atmosphere import R_AIR
from hypyrider.off_design_flow import OffDesignFlow, expansion_curve, flat_upper_surface
from hypyrider.optimizer import Leg, fly, optimize_waverider


def flow_of(surface, M):
    return OffDesignFlow(M, 1.4, surface.flow_table["Theta (radians)"].iloc[-1])


@pytest.fixture(scope="module")
def mach_4():
    """The shape of test_against_published_mach_4_waverider()."""
    surface = optimize_waverider(cockrell_condition(), np.radians(8.1), 0.6096, starts=[START], **QUICK, limits={
        "nose": (0.4995, 0.5005), "volumetric_efficiency": (0.112, None), "span_to_length": (None, 0.824)}).surface
    return surface, flow_of(surface, 4.0)


def tunnel(M):
    """2e6 per foot, as in cockrell_condition()."""
    T = 610 / 1.8 / (1 + 0.2 * M**2)
    rho = 2e6 / 0.3048 * viscosity(T) / (M * np.sqrt(1.4 * R_AIR * T))
    return FlightCondition(M, rho * R_AIR * T, T, T_wall=585 / 1.8)


@pytest.mark.parametrize("alpha, CL, CD", [
    (-4, -0.036, 0.0075), (0, 0.040, 0.0074), (2, 0.079, 0.0120), (4, 0.117, 0.0194), (8, 0.197, 0.0443)])
def test_mach_4_waverider_against_cfd(mach_4, alpha, CL, CD):
    """
    NASA-TM-109739, Fig. 5.14: Navier-Stokes solutions for the waverider as
    its design code drew it. Ours has the same length, cone, span and
    volumetric efficiency; the exact leading edge is not published.
    """
    ours = analyze(mach_4[0], cockrell_condition(), mach_4[1], alpha)
    assert np.isclose(ours["CL"], CL, rtol=0.08)
    assert np.isclose(ours["CD"], CD, rtol=0.03)


@pytest.mark.parametrize("M, CL_4, CL_8, L_D", [(3.5, 0.131, 0.222, 6.92), (4.0, 0.117, 0.200, 6.69),
                                                (4.63, 0.107, 0.186, 6.21)])
def test_against_tunnel_model_near_the_design_mach_number(mach_4, M, CL_4, CL_8, L_D):
    """NASA-TM-109739, Fig. 5.16: measured lift at 4 and 8 deg, and best L/D. The model has a bulge on top."""
    surface, flow = mach_4
    for alpha, measured in ((4, CL_4), (8, CL_8)):
        assert np.isclose(analyze(surface, tunnel(M), flow, alpha)["CL"], measured, rtol=0.05)
    best = trim(surface, tunnel(M), flow)
    assert np.isclose(best["L_D"], L_D, rtol=0.09)
    assert 1.5 < best["alpha_deg"] < 3  # "near 2 deg" in the report


def test_leakage_far_below_the_design_mach_number(mach_4):
    """
    The same figure at Mach 2.3. The report shows the shock standing well off
    the leading edge there, so pressure leaks to the top. The leakage model
    comes from our own marched flows and has not been fitted to these data.
    """
    for alpha, measured in ((4, 0.178), (8, 0.298)):
        assert np.isclose(analyze(mach_4[0], tunnel(2.3), mach_4[1], alpha)["CL"], measured, rtol=0.06)
        assert analyze(mach_4[0], tunnel(2.3), mach_4[1], alpha, leakage=False)["CL"] / measured > 1.1


def test_against_a_mach_6_waverider():
    """
    AIAA 98-0682, Fig. 6: a Mach 6 model 18 in long, 12.07 in wide, with a
    planform of 98.62 in^2 and a lower surface at about 11.1 deg. It was drawn
    from many cones, so ours is a different shape with the same size and lower
    angle. The upper surfaces differ, so only positive incidence is compared.
    Its Reynolds number is taken as 2e6 per foot (the tests ran from 1 to 4e6).
    """
    T = 500 / (1 + 0.2 * 6**2)
    rho = 2e6 / 0.3048 * viscosity(T) / (6 * np.sqrt(1.4 * R_AIR * T))
    condition = FlightCondition(6.0, rho * R_AIR * T, T, T_wall=320)
    surface = optimize_waverider(condition, np.radians(13), 0.4572, starts=[START], **QUICK, limits={
        "span_to_length": (0.665, 0.675), "planform_area": (0.0627, 0.0655)}).surface
    keel = surface.grid[0]
    assert np.isclose(np.degrees(np.arctan2(keel[0, 1] - keel[-1, 1], np.ptp(keel[:, 0]))), 11.1, atol=0.4)
    flow = flow_of(surface, 6.0)
    for alpha, CL, CD in ((0.35, 0.118, 0.0247), (3.5, 0.174, 0.0445), (5.7, 0.215, 0.0625), (9, 0.280, 0.0973)):
        ours = analyze(surface, condition, flow, alpha)
        assert np.isclose(ours["CL"], CL, rtol=0.12)
        assert np.isclose(ours["CD"], CD, rtol=0.13)


def test_design_point_is_recovered(mach_4):
    surface, flow = mach_4
    design = analyze(surface, cockrell_condition())
    same = analyze(surface, cockrell_condition(), flow, 0.0)
    for name in design:
        assert np.isclose(same[name], design[name], rtol=2e-3, atol=1e-9), name
    with pytest.raises(ValueError, match="off-design"):
        analyze(surface, cockrell_condition(), alpha_deg=1.0)


def test_expansion_of_the_lower_surface():
    Cp, largest = expansion_curve(6.0, 1.4)
    for degrees in (1, 5, 12):
        p_ratio = flat_upper_surface(6.0, 1.4, degrees)["p_ratio"]
        assert np.isclose(Cp(np.radians(degrees)), (p_ratio - 1) / (0.7 * 36), rtol=1e-4)
    assert np.isclose(largest, np.radians(30))


def test_trim(mach_4):
    surface, flow = mach_4
    condition = cockrell_condition()
    best = trim(surface, condition, flow)["L_D"]
    assert best >= max(analyze(surface, condition, flow, alpha)["L_D"] for alpha in np.arange(-1, 6, 0.5))
    lift = 0.1 * condition.dynamic_pressure * analyze(surface, condition)["planform_area"]
    assert np.isclose(trim(surface, condition, flow, lift)["CL"], 0.1, rtol=1e-4)
    with pytest.raises(ValueError, match="no angle of attack"):
        trim(surface, condition, flow, 100 * lift)


# Optimizing for a flight

CONDITIONS = [FlightCondition.at_altitude(M, h) for M, h in ((8, 30e3), (5, 24e3), (10, 33e3))]
SETUP = {"cone_angle": np.radians(7), "length": 10.0, "starts": [START], **QUICK,
         "limits": {"volumetric_efficiency": (0.18, None), "span_to_length": (None, 0.6)}}


def test_one_leg_at_the_design_point_changes_nothing():
    alone = optimize_waverider(CONDITIONS[0], **SETUP)
    leg = optimize_waverider(CONDITIONS[0], legs=[Leg(CONDITIONS[0], alpha_deg=0.0)], **SETUP)
    assert np.isclose(leg.performance["L_D_flight"], alone.performance["L_D"], rtol=1e-4)


def test_flight_optimum_beats_the_design_point_optimum_over_the_flight():
    legs = [Leg(condition, distance) for condition, distance in zip(CONDITIONS, (3, 1, 2))]
    alone = optimize_waverider(CONDITIONS[0], **SETUP)
    results, flown = fly(alone.surface, flow_of(alone.surface, 8.0), legs)
    assert np.isclose(6 / flown, sum(leg.distance / result["L_D"] for leg, result in zip(legs, results)))
    best = optimize_waverider(CONDITIONS[0], legs=legs, **SETUP)
    assert best.performance["L_D_flight"] > flown
    assert len(best.legs) == 3
    assert best.performance["volumetric_efficiency"] > 0.1798
