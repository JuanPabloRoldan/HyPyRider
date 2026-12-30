"""The marched flow around whole bodies, against exact theory, wind-tunnel data and SU2."""
import numpy as np
import pytest

from hypyrider.leakage import marching_setup, smooth_blunt_waverider
from hypyrider.marching_euler import march
from hypyrider.off_design_flow import cone_curve
from hypyrider.optimizer import leading_edge_from_shape
from hypyrider.waverider_geometry import build_lower_surface


class Cone:
    def __init__(self, angle):
        self.slope = np.tan(angle)

    def section(self, x):
        r = x * self.slope
        return r, r, lambda t: (0 * t, r * np.sqrt(np.maximum(1 - (1 - t**2)**2, 0)))


class SlabWing:
    """Delta wing of thickness 1 with round edges, starting at the front of a round nose of the same radius."""

    def __init__(self, sweep):
        self.sweep = np.radians(sweep)

    def section(self, x):
        flat, round_part = (x - 0.5) / np.tan(self.sweep), 0.5 / np.sin(self.sweep)
        tip = flat + round_part

        def shape(t):
            outside = np.maximum(tip * (1 - t**2) - flat, 0) / round_part
            return 0 * t, 0.5 * np.sqrt(np.maximum(1 - outside**2, 0))
        return tip, 0.5 * np.sin(self.sweep), shape


@pytest.mark.parametrize("M, depth", [(4.0, 0.4), (8.0, 0.28)])
def test_cone_matches_taylor_maccoll(M, depth):
    """On a coarse grid. With 80 x 40 cells the difference at Mach 8 falls to 0.3%."""
    run = march(Cone(np.radians(10)), M, 0.04, 1.0, depth=lambda x: depth * x, n_out=40, n_around=20, tip_cells=10)
    Cp = (run.p[-1] - 1) / (0.7 * M**2)
    assert np.isclose(Cp.mean(), cone_curve(M, 1.4)[0](np.radians(10)), rtol=0.015)
    assert np.ptp(Cp) < 0.04 * Cp.mean()


@pytest.mark.parametrize("sweep, alpha, x, measured", [
    # distance from the edge along the surface, over the thickness: lowest and highest p / p_inf of the stations
    (70, 30, 5, {0.0: (11.5, 13), 0.27: (29, 35), 0.52: (40, 45), 0.8: (37, 42), 1.5: (36, 40)}),
    (80, 30, 6, {0.0: (4.8, 7), 0.2: (12, 15.5), 0.4: (20.5, 28), 0.59: (30, 36), 0.8: (32, 38), 1.5: (34, 37)})])
def test_blunt_delta_wings_at_mach_9_6(sweep, alpha, x, measured):
    """NASA TN D-2708, Fig. 10(g): pressure across the windward side of blunt slab wings, read from the plot."""
    run = march(SlabWing(sweep), 9.6, 0.9, 6.3, np.radians(alpha), n_out=40, n_around=80,
                depth=lambda x: np.tan(np.radians(alpha + 9)) * x + 1.5)
    at = np.argmin(np.abs(run.x - x))
    y, z = run.y[at], run.z[at]
    along = np.append(0, np.cumsum(np.hypot(np.diff(y), np.diff(z) * np.sin(np.radians(sweep)))))
    from_edge = along[np.argmax(z)] - 0.5 * (along[1:] + along[:-1])
    for distance, (low, high) in measured.items():
        p = np.interp(distance, from_edge[::-1], run.p[at][::-1])
        assert 0.95 * low < p < 1.05 * high, distance


@pytest.mark.parametrize("M, alpha, radius, CL, CD", [(4.0, 4.0, 1 / 150, 0.009839, 0.001514),
                                                      (8.0, 0.0, 1 / 300, 0.003342, 0.000385)])
def test_waverider_forces_match_su2(M, alpha, radius, CL, CD):
    """
    SU2 8.5.0, Euler, AUSM with a Van Albada limiter, on 192,000 hexahedra
    between the same two stations (tools/su2_cases.py writes such cases).
    Half of a Mach 8 waverider of length 1, on a reference area of 1.
    """
    from hypyrider.conical_flow_analyzer import ConicalFlowAnalyzer
    theta_s = ConicalFlowAnalyzer(8.0, 1.4).shock_angle(np.radians(7))
    edge, _ = leading_edge_from_shape((0.5, 0.7, 0.03, 0.04, 0.03), theta_s, 1.0)
    surface = smooth_blunt_waverider(build_lower_surface(8.0, 1.4, theta_s, edge, 20), 8.0, 1.4, radius)
    body, x_start, depth = marching_setup(surface, M, 1.4, alpha)
    force = march(body, M, x_start, body.x_end, np.radians(alpha), depth=depth, n_out=30, n_around=60,
                  lowest_pressure=0).force[-1] / (0.7 * M**2)
    a = np.radians(alpha)
    assert np.isclose(force[1] * np.cos(a) - force[0] * np.sin(a), CL, rtol=0.015)
    assert np.isclose(force[0] * np.cos(a) + force[1] * np.sin(a), CD, rtol=0.02)


def test_a_shallow_grid_is_refused():
    with pytest.raises(ValueError, match="leaves the grid"):
        march(Cone(np.radians(10)), 4.0, 0.1, 1.0, depth=lambda x: 0.25 * x, n_out=20, n_around=20)
