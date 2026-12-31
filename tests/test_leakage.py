"""Pressure that escapes around the leading edge, and the fit that analyze() uses."""
import numpy as np
import pytest

from hypyrider.aerodynamics import FlightCondition, analyze
from hypyrider.conical_flow_analyzer import ConicalFlowAnalyzer
from hypyrider.leakage import leakage_factors, leakage_from_march, smooth_blunt_waverider
from hypyrider.off_design_flow import OffDesignFlow
from hypyrider.optimizer import leading_edge_from_shape
from hypyrider.waverider_geometry import build_lower_surface

THETA_S = ConicalFlowAnalyzer(8.0, 1.4).shock_angle(np.radians(7))
FLOW = OffDesignFlow(8.0, 1.4, THETA_S)


def sharp():
    edge, _ = leading_edge_from_shape((0.5, 0.7, 0.03, 0.04, 0.03), THETA_S, 1.0)
    return build_lower_surface(8.0, 1.4, THETA_S, edge, 20)


@pytest.fixture(scope="module")
def marched():
    """Lift and drag factors for two edge radii, at the design point and at half the design Mach number."""
    runs = {}
    for radius in (1 / 150, 1 / 300):
        surface = smooth_blunt_waverider(sharp(), 8.0, 1.4, radius)
        for M, alpha in ((8.0, 0.0), (4.0, 4.0)):
            runs[radius, M] = leakage_from_march(surface, FLOW, M, alpha)
    return runs


def test_shock_seals_the_edge_only_at_the_design_point(marched):
    assert np.isclose(marched[1 / 300, 8.0]["lift"], 1, atol=0.02)
    assert 0.88 < marched[1 / 300, 4.0]["lift"] < 0.95


@pytest.mark.parametrize("M", [8.0, 4.0])
def test_twice_the_edge_radius_hardly_changes_it(marched, M):
    """
    As in the tunnel: NASA TN D-3634, Fig. 2, has three leading edges on one
    67 deg wing, from sharp to a radius of 5.4% of its leading-edge piece. At
    Mach 2.3 and 3.95 their lift curves lie on top of each other.
    """
    assert np.isclose(marched[1 / 150, M]["lift"], marched[1 / 300, M]["lift"], atol=0.035)


def test_fit_follows_the_march(marched):
    for M, alpha in ((8.0, 0.0), (4.0, 4.0)):
        lift, drag = leakage_factors(sharp(), M, 1.4, alpha)
        assert np.isclose(lift, marched[1 / 300, M]["lift"], atol=0.04)
        assert np.isclose(drag, marched[1 / 300, M]["drag"], atol=0.04)


def test_fit_is_continuous_and_grows_away_from_the_design_point():
    surface = sharp()
    assert leakage_factors(surface, 8.0, 1.4, 5.0) == pytest.approx((1, 1), abs=1e-4)
    assert leakage_factors(surface, 10.0, 1.4, 5.0) == (1, 1)
    lift = [leakage_factors(surface, M, 1.4, 4.0)[0] for M in (7.9, 7.0, 6.0, 5.0, 4.0)]
    assert lift[0] > 0.99
    assert np.all(np.diff(lift) < 0)


def test_analyze_applies_it_to_pressure_only():
    condition = FlightCondition.at_altitude(4.0, 25e3)
    with_leakage = analyze(sharp(), condition, FLOW, 4.0)
    without = analyze(sharp(), condition, FLOW, 4.0, leakage=False)
    factor = leakage_factors(sharp(), 4.0, 1.4, 4.0)[1]
    assert np.isclose(with_leakage["CD_pressure"], factor * without["CD_pressure"])
    assert with_leakage["CD_friction"] == without["CD_friction"]
    assert with_leakage["CL"] < without["CL"]


def test_fit_is_refused_outside_its_runs():
    """The fit would turn the lift negative at Mach 1.5, and at half the design Mach number for very narrow shapes."""
    with pytest.raises(ValueError, match="half the design Mach number"):
        leakage_factors(sharp(), 3.9, 1.4)
    condition = FlightCondition.at_altitude(2.0, 15e3)
    with pytest.raises(ValueError, match="leakage=False"):
        analyze(sharp(), condition, FLOW)
    assert analyze(sharp(), condition, FLOW, leakage=False)["CL"] > 0

    edge, _ = leading_edge_from_shape((0.5, 0.2, 0, 0, 0), THETA_S, 1.0)
    narrow = build_lower_surface(8.0, 1.4, THETA_S, edge, 20)
    with pytest.raises(ValueError, match="too narrow"):
        leakage_factors(narrow, 4.0, 1.4)
    assert leakage_factors(narrow, 8.0, 1.4) == pytest.approx((1, 1), abs=1e-4)
