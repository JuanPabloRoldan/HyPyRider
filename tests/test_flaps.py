"""Flaps: exact corner flow, wind-tunnel flaps, elevons and tails, and trim."""
from dataclasses import replace

import numpy as np
import pytest
from test_off_design_aerodynamics import mach_4, tunnel  # noqa: F401
from test_optimizer import QUICK, START
from test_stability import su2_shape

from hypyrider.aerodynamics import FlightCondition, _cells, analyze, upper_grid
from hypyrider.flaps import Flap, _faces, separates, turn
from hypyrider.off_design_flow import expansion_curve, wedge_curves
from hypyrider.optimizer import Leg, optimize_waverider
from hypyrider.stability import pitch, trim_with_flap

CONDITION = FlightCondition.at_altitude(8.0, 30000)


@pytest.fixture(scope="module")
def vehicle():
    return su2_shape()


@pytest.mark.parametrize("mach", [2.0, 4.0, 8.0])
def test_turn_matches_the_other_corner_solvers(mach):
    angles = np.radians([1, 5, 10, 20])
    p, T, M2 = turn(mach, angles)
    assert np.allclose((p - 1) / (0.7 * mach**2), wedge_curves(mach, 1.4)[0](angles), rtol=1e-3)
    assert np.allclose(T * (1 + 0.2 * M2**2), 1 + 0.2 * mach**2)
    p, T, M2 = turn(mach, -angles)
    assert np.allclose((p - 1) / (0.7 * mach**2), expansion_curve(mach, 1.4)[0](angles), rtol=1e-3)
    assert np.allclose(turn(M2, angles * 0)[0], 1)


def test_turn_at_its_ends():
    with pytest.raises(ValueError, match="detaches"):
        turn(2.0, np.radians(30))
    with pytest.raises(ValueError, match="supersonic"):
        turn(0.9, 0.1)
    assert turn(8.0, np.radians(-80))[0] < 1e-9  # a vacuum


@pytest.mark.parametrize("degrees, theirs, measured", [(30, 28.6, 29.6), (20, 14.2, 14.2)])
def test_flap_pressure_in_a_mach_8_tunnel(degrees, theirs, measured):
    """
    NASA TN D-4308, p. 14 and Fig. 9: flap on a plate, over the pressure on the
    plate, at the highest Reynolds number, which had no separation. Mach 7.8 is
    the upper end of the range given for the plate, reached at high Reynolds
    number; at the lower end, 7.4, ours is 9% lower. For 20 deg the text says the
    pressure "approaches the inviscid value of 14.2".
    """
    ours = turn(7.8, np.radians(degrees))[0]
    assert np.isclose(ours, theirs, rtol=0.01)
    assert np.isclose(ours, measured, rtol=0.05)


def test_separation_warning():
    """NASA TN D-4308: laminar flow separated ahead of 10, 20 and 30 deg flaps; NASA Memo 1-21-59A, Fig. 9."""
    assert separates(7.4, np.radians([10, 20, 30]), 1e6, np.inf).all()
    assert not separates(7.8, np.radians(20), 1e7, 0)
    assert separates(3.0, np.radians(20), 1e7, 0) and not separates(3.0, np.radians(17), 1e7, 0)
    assert not separates(8.0, np.radians(-20), 1e6, np.inf)


@pytest.mark.parametrize("mach, alpha, deflection, measured", [
    (5.37, 0.7, -15, 0.0244), (7.38, 0.5, -15, 0.0207), (7.38, 3.4, -15, 0.0185), (7.38, 3.4, -6.5, 0.0074),
    (10.6, 0.5, -15, 0.0191), (10.6, 0.5, -6.5, 0.0063), (10.6, 3.5, -15, 0.0164), (10.6, 3.5, -6.5, 0.0057)])
def test_moment_of_a_tail_up_to_mach_10(mach, alpha, deflection, measured):
    """
    NASA TN D-6577, Fig. 8(h) to (j): moment added by deflecting the tail of an
    all-body aircraft. The tail (Fig. 1) has 12.5% of the reference area, turns
    20.17 cm behind the moment reference on a chord of 32.17 cm, and is a wedge
    up to half its chord and flat behind, 4% thick. We take it to be alone in
    the freestream. That is 14 to 22% low here.
    """
    def normal_force(degrees):
        half = [turn(mach, np.radians(sign * degrees + np.array([np.degrees(np.arctan(0.04)), 0])))[0].mean()
                for sign in (1, -1)]
        return (half[0] - half[1]) / (0.7 * mach**2)
    change = normal_force(alpha + deflection) * np.cos(np.radians(deflection)) - normal_force(alpha)
    ours = -0.125 * 20.17 / 32.17 * change
    assert 0.75 < ours / measured < 0.9


@pytest.mark.parametrize("name, chord, inner, outer, low, high, measured", [  # Mach: {angle: -change of Cm}
    ("ailerons", 1.80, 6.14, 9.90, 0.80, 1.01, {
        2.3: {0: 0.0086, 4: 0.0082, 8: 0.0081}, 4.0: {0: 0.0049, 4: 0.0059, 8: 0.0071},
        4.63: {0: 0.0046, 4: 0.0058, 8: 0.0073}}),
    ("elevons", 2.36, 1.75, 6.14, 0.98, 1.40, {
        2.3: {0: 0.0059, 8: 0.0067}, 4.0: {0: 0.0026, 8: 0.0039}, 4.63: {0: 0.0022, 4: 0.0028, 8: 0.0037}})])
def test_elevons_and_ailerons_of_a_waverider(mach_4, name, chord, inner, outer, low, high, measured):  # noqa: F811
    """
    NASA TP-3559, Fig. 43: moment added by 20 deg of elevon, and by 20 deg of
    aileron on top of that, on the straight-wing vehicle. Sizes (inches) are
    from Fig. 11, with the mean chord behind the hinge line scaled from the
    drawing. The trailing edges are at half the height of the base. Ours is the
    pure waverider without canopy and engine.
    """
    surface, flow = mach_4
    length, area = 26.60 * 0.0254, 2.202 * 0.3048**2  # Table 3; the moments are about 16.63 in
    flap = Flap(chord / 24, inner / 9.9, outer / 9.9, trailing_edge=0.5)
    for mach, points in measured.items():
        condition = replace(tunnel(mach), base_pressure_ratio=0.3)
        for alpha, change in points.items():
            moments = []
            for deflection in (0, 20):
                r = analyze(surface, condition, flow, alpha, flap=flap.deflected(deflection))
                moments.append((r["Cm"] + 0.693 * r["CN"]) * r["planform_area"] * r["length"] / area / length)
            assert low < (moments[0] - moments[1]) / change < high, (mach, alpha)


def test_flap_closes_the_base(vehicle):
    """Its two faces and the base in front of it form a closed wedge, apart from its flat sides."""
    lower = vehicle[0].grid
    below, above, base, *_ = _faces(Flap(0.1, 0.2, 0.7, 5.0, 0.4), lower, upper_grid(vehicle[0]), 10.0, 50)
    areas = [_cells(grid)[0].sum(axis=(0, 1)) for grid in (below, above, base)]
    below, above, base = (a * s for a, s in zip(areas, (-np.sign(areas[0][1]), np.sign(areas[1][1]),
                                                       -np.sign(areas[2][0]))))
    assert np.allclose((below + above + base)[:2], 0, atol=2e-3 * np.linalg.norm(below))


def test_undeflected_flap_carries_the_pressure_ahead_of_it(vehicle):
    surface, flow = vehicle
    inviscid = FlightCondition(8.0, 1e12, 200.0, transition_reynolds=np.inf)
    plain, longer = (analyze(surface, inviscid, flap=flap) for flap in (None, Flap(0.05, 0, 0.3)))
    strip = 0.3 * surface.grid[:, -1, 2].max() * 0.05 * plain["length"] * 2
    p = flow.cell_conditions(surface.grid[:8, -1], inviscid)[0].mean() / inviscid.p - 1
    assert np.isclose((longer["CL"] - plain["CL"]) * plain["planform_area"], p * strip / (0.7 * 64), rtol=0.02)


def test_flap_covers_the_base_drag(vehicle):
    condition = replace(CONDITION, base_pressure_ratio=0.3)
    plain, whole, half = (analyze(vehicle[0], condition, flap=flap) for flap in (None, Flap(0.1), Flap(0.1, 0.5)))
    assert np.isclose(whole["CD_base"], 0, atol=0.01 * plain["CD_base"])
    assert 0 < half["CD_base"] < plain["CD_base"]


def test_trailing_edge_down_pitches_the_nose_down(vehicle):
    surface, flow = vehicle
    up, level, down = (analyze(surface, CONDITION, flow, 1.0, flap=Flap(0.1, deflection_deg=d)) for d in (-10, 0, 10))
    assert up["Cm"] > level["Cm"] > down["Cm"]
    assert up["CL"] < level["CL"] < down["CL"]
    plain, flapped = pitch(surface, CONDITION, flow), pitch(surface, CONDITION, flow, flap=Flap(0.1))
    assert flapped["x_neutral"] > plain["x_neutral"] + 0.02  # area at the back stabilizes


def test_trim_with_flap(vehicle):
    surface, flow = vehicle
    flap, cg, weight = Flap(0.1), (0.62, -0.02), 1.2 * analyze(surface, CONDITION)["CL"]
    area = analyze(surface, CONDITION)["planform_area"]
    lift = weight * area * CONDITION.dynamic_pressure
    result = trim_with_flap(surface, CONDITION, flow, flap, cg, lift=lift)
    assert np.isclose(result["CL"], weight, rtol=1e-3)
    assert abs(result["Cm_cg"]) < 1e-5
    again = pitch(surface, CONDITION, flow, result["alpha_deg"], cg, flap=flap.deflected(result["deflection_deg"]))
    assert again["Cm_cg"] == result["Cm_cg"]

    best = trim_with_flap(surface, CONDITION, flow, flap, cg)
    assert abs(best["Cm_cg"]) < 1e-5
    for alpha in (best["alpha_deg"] - 0.5, best["alpha_deg"] + 0.5):
        assert trim_with_flap(surface, CONDITION, flow, flap, cg, alpha_deg=alpha)["L_D"] < best["L_D"]


def test_trim_with_flap_says_what_is_out_of_reach(vehicle):
    surface, flow = vehicle
    with pytest.raises(ValueError, match="cannot balance"):
        trim_with_flap(surface, CONDITION, flow, Flap(0.02), (0.9, 0.0), alpha_deg=0)
    with pytest.raises(ValueError, match="gives a lift"):
        trim_with_flap(surface, CONDITION, flow, Flap(0.1), (0.6, 0.0), lift=1e9)
    with pytest.raises(ValueError, match="not both"):
        trim_with_flap(surface, CONDITION, flow, Flap(0.1), (0.6, 0.0), lift=1e5, alpha_deg=0)
    with pytest.raises(ValueError, match="too short"):
        analyze(surface, CONDITION, flap=Flap(0.02, trailing_edge=1.0))
    with pytest.raises(ValueError, match="inner"):
        Flap(0.1, 0.8, 0.5)


def test_optimizer_finds_a_balanced_and_stable_shape():
    """Without a flap no shape was found that is both, see docs/manual/stability.md."""
    limits = {"volume": (8, None), "span_to_length": (None, 0.8), "static_margin": (0.01, None)}
    leg = Leg(FlightCondition.at_altitude(6.0, 26000), alpha_deg=1.0)
    best = optimize_waverider(CONDITION, np.radians(7), 10, limits=limits, cg=(0.59, -0.02), flap=Flap(0.1),
                              starts=[START], legs=[leg], **QUICK | {"max_iterations": 40})
    (flown,) = best.legs
    for result in (best.performance, flown):
        assert abs(result["Cm_cg"]) < 1e-4
        assert abs(result["deflection_deg"]) < 20
    assert flown["static_margin"] > 0.0099
    with pytest.raises(ValueError, match="give cg"):
        optimize_waverider(CONDITION, np.radians(7), 10, flap=Flap(0.1))
