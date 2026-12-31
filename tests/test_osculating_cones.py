"""Waveriders from many cones: exact limits, our marched flow, and a NASA tunnel model."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from hypyrider.aerodynamics import FlightCondition, _cells, analyze, lower_edge_conditions, viscosity
from hypyrider.atmosphere import R_AIR
from hypyrider.blunt_leading_edge import blunt_leading_edge
from hypyrider.conical_flow_analyzer import ConicalFlowAnalyzer
from hypyrider.heating import heating
from hypyrider.leading_edge import leading_edge_from_planform
from hypyrider.leakage import leakage_from_march, smooth_blunt_waverider
from hypyrider.oblique_shock_solver import ObliqueShockSolver
from hypyrider.off_design_flow import OffDesignFlow
from hypyrider.optimizer import OSCULATING_STARTS, optimize_waverider
from hypyrider.osculating_cones import ShockCurve, build_osculating_surface, osculating_planes
from hypyrider.upper_surface import _expand
from hypyrider.waverider_geometry import UpperSurface, build_lower_surface

CONDITION = FlightCondition.at_altitude(8.0, 30e3)


class Arc:
    """A round shock, which makes every cone the same one."""

    def __init__(self, radius, half_span):
        self.depth, self.half_span = radius, half_span

    def at(self, z):
        height = np.sqrt(self.depth**2 - np.asarray(z)**2)
        return -height, z / height, self.depth**2 / height**3


# Exact limits

@pytest.fixture(scope="module")
def pair():
    """The same vehicle from one cone and from many equal ones."""
    theta_s, z = np.radians(12), 6 * np.linspace(0, 1, 31)
    y = -2.5 - 0.02 * z**2
    one = build_lower_surface(8.0, 1.4, theta_s, leading_edge_from_planform(y, z, theta_s), 30)
    return one, build_osculating_surface(8.0, 1.4, theta_s, y, z, Arc(np.hypot(y[-1], 6), 6.0), 30)


def test_round_shock_gives_the_single_cone(pair):
    one, many = pair
    assert np.allclose(one.grid, many.grid, atol=1e-12)
    assert np.allclose(many.vertex, 0, atol=1e-12)


def test_everything_downstream_agrees_with_the_single_cone(pair):
    """Forces, rounded edge, off-design flow and heating each look the flow up through the cones."""
    flow = OffDesignFlow(8.0, 1.4, np.radians(12))
    one, many = (blunt_leading_edge(surface, 0.01) for surface in pair)
    assert np.allclose(one.edge, many.edge, atol=1e-10)
    for alpha in (0.0, 4.0):
        first, second = (analyze(surface, CONDITION, flow, alpha) for surface in (one, many))
        for name in first:
            assert np.isclose(first[name], second[name], rtol=1e-3, atol=1e-6), name
    first, second = (heating(surface, CONDITION, flow=flow, alpha_deg=4.0)["CH0_kg_m2_s"] for surface in (one, many))
    assert np.allclose(first, second, rtol=5e-3)


def test_flat_shock_gives_a_wedge():
    theta_s, z = np.radians(12), np.linspace(0, 3, 21)
    depth = 10 * np.tan(theta_s)
    surface = build_osculating_surface(8.0, 1.4, theta_s, -depth * z / 3, z, ShockCurve(depth, 3.0, 0.0), 20)
    shock = ObliqueShockSolver(1.4).calculate_post_shock_conditions(8.0, theta_s)
    centre = _cells(surface.grid)[1]
    p, _, M = lower_edge_conditions(surface, surface.from_vertex(centre), CONDITION)
    assert np.allclose(p / CONDITION.p, shock["P2_P1"], rtol=1e-3)
    assert np.allclose(M, shock["M2"], rtol=1e-3)
    fall = np.diff(surface.grid[:-1, :, 1], axis=1) / np.diff(surface.grid[:-1, :, 0], axis=1)
    assert np.allclose(np.arctan(-fall), shock["delta"], rtol=1e-3)
    assert np.allclose(np.ptp(surface.grid[..., 2], axis=1), 0, atol=1e-9)  # nothing moves sideways


def test_shapes_that_do_not_fit_are_refused():
    theta_s, z = np.radians(12), np.linspace(0, 3, 21)
    depth = 10 * np.tan(theta_s)
    shock = ShockCurve(depth, 3.0, 0.5 * depth, 1.0)
    good = -0.5 * depth * z / 3
    assert osculating_planes(good, z, theta_s, shock)[2] == 0
    for y, curve in ((good - 0.2 * np.sin(np.pi * z / 3 * 3), shock),        # moves away from the shock and back
                     (good - 0.1, shock),                                     # ends below the shock
                     (good, ShockCurve(depth, 3.0, 0.5 * depth, 2.7))):       # the shock turns too tightly
        assert osculating_planes(y, z, theta_s, curve)[2] > 0
        with pytest.raises(ValueError, match="does not fit"):
            build_osculating_surface(8.0, 1.4, theta_s, y, z, curve)
    for wrong in ({"depth": 0}, {"flat": 3.0}, {"exponent": 2.0, "flat": 1.0}):
        with pytest.raises(ValueError):
            ShockCurve(**{"depth": 1.0, "half_span": 3.0, "rise": 0.2} | wrong)


# Three-dimensional flow

def test_marched_flow_under_a_flat_shock():
    """
    marching_euler knows nothing of cones. Lift, drag and centre of pressure at
    the design point, and the flow next to the centreline, where an inlet would be.
    """
    theta_s = ConicalFlowAnalyzer(8.0, 1.4).shock_angle(np.radians(7))
    depth, half_span = 10 * np.tan(theta_s), 3.8
    z = half_span * np.linspace(0, 1, 151)**1.3
    f = z / half_span
    y = PchipInterpolator(np.linspace(0, 1, 5), [0, -0.05, -0.2, -0.4, -0.6])(f) * depth
    sharp = build_osculating_surface(8.0, 1.4, theta_s, y, z, ShockCurve(depth, half_span, 0.4 * depth, 1.9), 40)
    run = leakage_from_march(smooth_blunt_waverider(sharp, 8.0, 1.4, 10 / 600), OffDesignFlow(8.0, 1.4, theta_s), 8.0)
    assert np.isclose(run["lift"], 1, atol=0.03)
    assert np.isclose(run["drag"], 1, atol=0.03)
    assert abs(run["shift"]) < 0.006
    field = run["march"].field
    z_cell = 0.25 * (field["z"][1:, 1:] + field["z"][1:, :-1] + field["z"][:-1, 1:] + field["z"][:-1, :-1])
    shock_layer = (field["p"] > 1.9) & (z_cell < 1.0)
    assert np.degrees(np.abs(field["w"] / field["u"])[shock_layer].max()) < 0.4  # 1.9 under a single cone
    wall = run["march"]
    near = (0.5 * (wall.z[-1][1:] + wall.z[-1][:-1]) < 1.0) & (np.arange(len(wall.p[-1])) < 25)
    wedge = ObliqueShockSolver(1.4).calculate_post_shock_conditions(8.0, theta_s)["P2_P1"]
    assert np.allclose(wall.p[-1][near], wedge, rtol=0.06)


# Wind tunnel

class Drawn:
    """A shock with a given curvature: y'' at fractions of the half-span, scaled so that it rises by `rise`."""

    def __init__(self, depth, half_span, rise, fractions, bend):
        self.depth, self.half_span = depth, half_span
        self._bend = PchipInterpolator(np.array(fractions) * half_span, bend)
        self._slope = self._bend.antiderivative()
        self._height = self._slope.antiderivative()
        self._scale = rise / self._height(half_span)

    def at(self, z):
        return -self.depth + self._scale * self._height(z), self._scale * self._slope(z), self._scale * self._bend(z)


@pytest.fixture(scope="module")
def nasa_mach_6():
    """
    The Mach 6 model of AIAA 98-0682, 18 in long, redrawn from its figures.

    The leading edge is the outline of the front view in Fig. 1(b), and the
    upper surface at the base comes from the same view. The bend of the shock
    was adjusted until the planform (Fig. 5(a)) and the lower surface at the
    base (Fig. 1(b)) came out right. No pressure or force was used for that.
    The shock angle of 16 deg gives the lower Cp of 0.080 that its design code
    has at the leading edge in Fig. 5. The upper streamlines fall as parabolas.
    """
    length, half, theta_s = 0.4572, 0.3353, np.radians(16)
    front = np.array([(0, 0), (.0147, 0), (.0342, .0074), (.05, .0142), (.0658, .0358), (.0816, .0526),
                      (.0947, .0684), (.1263, .1), (.15, .1126), (.1895, .1232), (.2421, .1353), (.2947, .1463),
                      (half, .1537)])
    f = np.linspace(0, 1, 61)**1.2
    y, z = -PchipInterpolator(*front.T)(f * half) * length, f * half * length
    depth = length * np.tan(theta_s)
    shock = Drawn(depth, half * length, depth + y[-1], (0, .12, .25, .4, .6, .8, 1),
                  (3.185, 2.01, 3.657, 2.667, 1.533, .589, .058))
    surface = build_osculating_surface(6.0, 1.4, theta_s, y, z, shock, 30)

    nose, base = surface.grid[:, 0], surface.grid[:, -1]
    top = np.interp(nose[:, 2] / length, [0, .032, .045, .1], [-.109, -.109, -.1116, -.155]) * length
    wing = np.interp(nose[:, 2], base[:, 2], base[:, 1]) + 0.008 * length * (1 - f**4)
    end = np.minimum(np.maximum(top, wing), nose[:, 1])
    t = np.linspace(0, 1, 31)
    x = nose[:, :1] + (length - nose[:, :1]) * t
    grid = np.stack([x, nose[:, 1:2] + (end - nose[:, 1])[:, None] * t**2, np.repeat(nose[:, 2:], 31, axis=1)], axis=-1)
    along, chord = np.gradient(grid[..., 1], axis=1), np.gradient(x, axis=1)
    fall = np.divide(along, chord, out=np.zeros_like(x), where=chord > 1e-9)
    across = np.gradient(grid[..., 1], z, axis=0) - fall * np.gradient(x, z, axis=0)
    turned = np.arcsin(np.maximum(-fall, 0) / np.sqrt(1 + fall**2 + across**2))
    turned[:, 0] = 0
    upper = UpperSurface(grid, _expand(np.full(x.shape, 6.0), turned, 1.4), np.ones_like(x))
    return replace(surface, upper=upper), OffDesignFlow(6.0, 1.4, theta_s), length


def tunnel_mach_6():
    """2 million per foot, between the 1 and 4 million of the tests; which one Fig. 6 shows is not said."""
    T = 500 / (1 + 0.2 * 6**2)
    rho = 2e6 / 0.3048 * viscosity(T) / (6 * np.sqrt(1.4 * R_AIR * T))
    return FlightCondition(6.0, rho * R_AIR * T, T, T_wall=320)


def test_nasa_model_has_the_right_size(nasa_mach_6):
    surface, _, length = nasa_mach_6
    result = analyze(surface, tunnel_mach_6())
    assert np.isclose(result["planform_area"], 98.62 * 0.0254**2, rtol=0.03)
    assert np.isclose(result["volumetric_efficiency"], 0.141, rtol=0.02)
    base = surface.grid[:, -1] / length  # heights of the lower surface in Fig. 1(b)
    assert np.allclose(np.interp([0, .05, .113, .179, .26], base[:, 2], -base[:, 1]),
                       [.2037, .1937, .157, .176, .1663], atol=0.004)
    # Planform, Fig. 5(a)
    assert np.allclose(np.interp([.044, .061, .167], surface.grid[:, 0, 2] / length, surface.grid[:, 0, 0] / length),
                       [.062, .115, .611], atol=0.04)


def test_nasa_model_pressures(nasa_mach_6):
    """Fig. 5(b) to (f): the design code of the model, WIPAR, and the pressure taps (x/L, z/L, Cp)."""
    surface, _, length = nasa_mach_6
    condition = tunnel_mach_6()
    centre = _cells(surface.grid)[1]
    p = lower_edge_conditions(surface, surface.from_vertex(centre), condition)[0]
    Cp = (p / condition.p - 1) / (0.7 * 36)

    def at(x, z):
        ahead = centre[:, 0, 0] < x * length
        rows = [(np.interp(x * length, c[:, 0], c[:, 2]), np.interp(x * length, c[:, 0], row))
                for c, row in zip(centre[ahead], Cp[ahead])]
        return np.interp(z * length, *np.transpose(rows))
    for x, z, wipar in ((.345, 0, .095), (.565, .1, .087), (.785, 0, .095), (.785, .1, .090), (.785, .2, .080)):
        assert np.isclose(at(x, z), wipar, rtol=0.05)
    for x, z, measured in ((.12, 0, .097), (.345, 0, .107), (.565, 0, .1065), (.79, 0, .1055),
                           (.345, .02, .1065), (.565, .03, .102), (.785, .03, .103), (.785, .047, .100),
                           (.785, .088, .094)):
        assert -0.14 < at(x, z) / measured - 1 < 0.02


def test_nasa_model_forces(nasa_mach_6):
    """
    Fig. 6. Lift and drag agree, but the centre of pressure lies 0.045 to 0.055
    of the length too far aft with the moment about the nose. The height of the
    reference point is not given. If it is 0.15 lengths below the nose, near
    the balance, 0.017 to 0.024 remain. The change with incidence is close.
    """
    surface, flow, _ = nasa_mach_6
    loads = []
    for alpha, CL, CD, Cm in ((0.4, 0.118, 0.0247, -0.0763), (4.7, 0.194, 0.053, -0.127), (9, 0.280, 0.0973, -0.186)):
        ours = analyze(surface, tunnel_mach_6(), flow, alpha)
        assert np.isclose(ours["CL"], CL, rtol=0.03)
        assert np.isclose(ours["CD"], CD, rtol=0.03)
        a = np.radians(alpha)
        CN, CA = CL * np.cos(a) + CD * np.sin(a), CD * np.cos(a) - CL * np.sin(a)
        assert 0.044 < ours["x_cp"] + Cm / CN < 0.056
        assert 0.016 < ours["x_cp"] + (Cm - 0.15 * CA) / CN < 0.026
        loads.append((CN, Cm, ours["CN"], ours["Cm"]))
    change = np.subtract(loads[-1], loads[0])
    assert np.isclose(change[3] / change[2], change[1] / change[0], atol=0.045)


# Optimizer

def test_optimizer_keeps_the_shock_flat():
    setup = {"condition": CONDITION, "cone_angle": np.radians(7), "length": 10.0, "n_points": 17, "n_steps": 12,
             "max_iterations": 150, "edge_radius": 0.01}
    best = optimize_waverider(**setup, osculating=True, starts=[OSCULATING_STARTS[-1]], limits={
        "volume": (20, None), "span_to_length": (None, 0.8), "flat": (0.4, None)})
    assert best.shape[2] > 0.399 and best.performance["volume"] > 19.9
    assert np.isclose(best.performance["L_D"], 4.70, rtol=0.05)  # the best single cone, with all default starts
    seen = best.surface.vertex[:, 0]
    assert seen[0] < -1e3 and seen.max() > -100  # nearly a wedge in the middle, cones outside
    with pytest.raises(ValueError, match="nose"):
        optimize_waverider(**setup, osculating=True, limits={"nose": (0.3, None)})
