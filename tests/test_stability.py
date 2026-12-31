"""Pitching moment, centre of pressure and stability: exact theory, SU2, and wind-tunnel data."""
import numpy as np
import pytest
from test_marching_euler import Cone
from test_off_design_aerodynamics import flow_of, mach_4, tunnel  # noqa: F401
from test_optimizer import QUICK, START

from hypyrider.aerodynamics import FlightCondition, analyze, viscosity
from hypyrider.atmosphere import R_AIR
from hypyrider.conical_flow_analyzer import ConicalFlowAnalyzer
from hypyrider.leading_edge import leading_edge_from_planform
from hypyrider.leakage import _theory, marching_setup, smooth_blunt_waverider
from hypyrider.marching_euler import march
from hypyrider.oblique_shock_solver import ObliqueShockSolver
from hypyrider.off_design_flow import OffDesignFlow, cone_curve
from hypyrider.optimizer import Leg, leading_edge_from_shape, optimize_waverider
from hypyrider.stability import pitch
from hypyrider.waverider_geometry import build_lower_surface

M, GAMMA, THETA_S = 8.0, 1.4, np.radians(14)
CONDITION = FlightCondition.at_altitude(M, 30000)


def curved_surface(n=81, n_steps=80):
    z = np.linspace(0, 2, n)
    return build_lower_surface(M, GAMMA, THETA_S, leading_edge_from_planform(-1 - 0.1 * z**2, z, THETA_S), n_steps)


def test_moment_matches_the_angular_momentum_of_the_flow():
    """
    The moment from what flows in through the shock and out through the base
    plane. It never sees the surface pressure. Moments are about the cone vertex.
    """
    s = curved_surface()
    x, y, z = s.grid[:, -1].T
    x, azimuth, r_body, r_shock = x[0], np.arctan2(z, -y), np.hypot(y, z), x[0] * np.tan(THETA_S)
    r_edge = np.hypot(*s.grid[:, 0, 1:].T)
    r = r_body + np.linspace(0, 1, 401)[:, None] * (r_shock - r_body)
    theta, t = np.arctan2(r, x), s.flow_table

    def at(column):
        return np.interp(theta, t["Theta (radians)"], t[column])

    shock = ObliqueShockSolver(GAMMA).calculate_post_shock_conditions(M, THETA_S)
    p = shock["P2_P1"] * at("P/P0") / t["P/P0"].iloc[-1]
    rho = GAMMA * shock["rho2_rho1"] * at("rho/rho0") / t["rho/rho0"].iloc[-1]
    v_max = np.sqrt(M**2 + 2 / (GAMMA - 1))
    u = v_max * (at("V_r") * np.cos(theta) - at("V_theta") * np.sin(theta))
    w = v_max * (at("V_r") * np.sin(theta) + at("V_theta") * np.cos(theta))

    # Nose-up moment y Fx - x Fy, with y = -r cos(azimuth)
    entering = -GAMMA * M**2 * (r_shock**3 - r_edge**3) / 3
    leaving = -np.trapezoid(((rho * u**2 + p - 1) * r - rho * u * w * x) * r, r, axis=0)
    moment = 2 * np.trapezoid((entering - leaving) * np.cos(azimuth), azimuth)

    result = analyze(s, FlightCondition(M, 1e12, 200.0, transition_reynolds=np.inf))  # next to no friction
    length, nose_x, nose_y = result["length"], *s.grid[0, 0, :2]
    about_vertex = result["Cm"] * length - nose_x * result["CN"] + nose_y * result["CA"]
    assert np.isclose(about_vertex * 0.5 * GAMMA * M**2 * result["planform_area"], moment, rtol=2e-3)


def test_centroid_matches_cross_sections():
    s = curved_surface(161, 160)
    x, y, z = np.moveaxis(s.grid, -1, 0)
    cuts = np.linspace(x.min(), x.max(), 401)
    areas, moments = [], []
    for cut in cuts:
        inside = np.flatnonzero(x[:, 0] <= cut)
        y_low, z_low = (np.array([np.interp(cut, x[i], v[i]) for i in inside]) for v in (y, z))
        a, b = np.append(y_low, y[inside[::-1], 0]), np.append(z_low, z[inside[::-1], 0])
        cross = a * np.roll(b, 1) - b * np.roll(a, 1)
        sign = np.sign(cross.sum()) or 1
        areas.append(0.5 * sign * cross.sum())
        moments.append(sign * np.sum((a + np.roll(a, 1)) * cross) / 6)
    volume, length = np.trapezoid(areas, cuts), np.ptp(cuts)
    result = analyze(s, CONDITION)
    assert np.isclose(result["x_centroid"], (np.trapezoid(areas * cuts, cuts) / volume - cuts[0]) / length, atol=1e-3)
    assert np.isclose(result["y_centroid"], (np.trapezoid(moments, cuts) / volume - y[0, 0]) / length, atol=1e-3)


def test_a_thin_blunt_edge_changes_little():
    sharp = curved_surface()
    blunt = smooth_blunt_waverider(sharp, M, GAMMA, 1e-4, n_edge=81, n_steps=80)
    a, b = analyze(sharp, CONDITION), analyze(blunt, CONDITION)
    for name in ("x_cp", "x_centroid", "y_centroid"):
        assert np.isclose(a[name], b[name], atol=2e-3), name


def test_base_drag_acts_at_the_base():
    """It pulls along x, at the height of the base, and has no lever arm along x."""
    s = curved_surface()
    low, none = (analyze(s, FlightCondition(M, CONDITION.p, CONDITION.T, base_pressure_ratio=r)) for r in (0.0, 1.0))
    height = (low["Cm"] - none["Cm"]) / (low["CA"] - none["CA"]) * low["length"]
    lowest, highest = s.grid[0, -1, 1] - s.grid[0, 0, 1], s.grid[:, 0, 1].max() - s.grid[0, 0, 1]
    assert lowest < height < highest


# Exact cones: Sims, NASA SP-3007, Table 2 and Eq. (36)

@pytest.mark.parametrize("mach, depth, slope", [(4.0, 0.4, 1.8377630), (8.0, 0.3, 1.9027991)])
def test_marched_cone_at_incidence_matches_the_tables(mach, depth, slope):
    alpha, angle = np.radians(2), np.radians(10)
    run = march(Cone(angle), mach, 0.04, 1.0, alpha, depth=lambda x: depth * x, n_out=40, n_around=40)
    normal = run.force[-1, 1] / (0.7 * mach**2) / (0.5 * np.pi * np.tan(angle)**2)
    assert np.isclose(normal / alpha, slope, rtol=0.02)
    assert np.isclose(-run.moment[-1] / run.force[-1, 1], 2 / 3 / np.cos(angle)**2, rtol=3e-3)


@pytest.mark.parametrize("mach, degrees, slope, excess", [
    (4, 7.5, 1.8516843, 0.28), (4, 15, 1.7949749, 0.13), (6, 10, 1.8752450, 0.12),
    (8, 7.5, 1.9037986, 0.11), (8, 15, 1.8575153, 0.06), (12, 10, 1.9345246, 0.05)])
def test_incidence_estimate_is_too_steep_on_cones(mach, degrees, slope, excess):
    """A known limit of the fast method: the lift slope of a whole cone, which air can flow around, is too high."""
    angle, alpha = np.radians(degrees), 1e-3
    around = np.pi * (np.arange(400) + 0.5) / 400
    Cp = cone_curve(float(mach), 1.4)[0](angle + np.arctan(np.tan(alpha) * np.cos(around)))
    ours = np.mean(Cp * np.cos(around)) / np.tan(angle) / alpha
    assert np.isclose(ours / slope - 1, excess, atol=0.01)


# SU2 8.5.0, Euler, 192,000 cells: tools/su2_cases.py --small, the 33 mm edge, with
# moments about the cone vertex, 10 m ahead of the nose. One half, on 1 m^2 and 1 m.
SU2 = {(8.0, 0.0): (0.334352, 5.468685), (8.0, 3.0): (0.737571, 11.991642),
       (4.0, 2.0): (0.886020, 14.273023), (4.0, 4.0): (1.275086, 20.521791)}


def su2_shape():
    theta_s = ConicalFlowAnalyzer(8.0, 1.4).shock_angle(np.radians(7))
    edge, _ = leading_edge_from_shape(START, theta_s, 10.0)
    return build_lower_surface(8.0, 1.4, theta_s, edge, 20), OffDesignFlow(8.0, 1.4, theta_s)


def test_marched_centre_of_pressure_matches_su2():
    surface = smooth_blunt_waverider(su2_shape()[0], 8.0, 1.4, 10 / 300)
    for mach, alpha in ((8.0, 0.0), (4.0, 4.0)):
        body, x_start, depth = marching_setup(surface, mach, 1.4, alpha)
        run = march(body, mach, x_start, body.x_end, np.radians(alpha), depth=depth, n_out=30, n_around=60,
                    lowest_pressure=0)
        normal, nose_down = SU2[mach, alpha]
        assert np.isclose(-run.moment[-1] / run.force[-1, 1], nose_down / normal, atol=0.01)  # 0.1% of the length


def test_fast_method_against_su2():
    """Without friction and on the same stretch of the vehicle, which leaves out the first bit of the nose."""
    sharp, flow = su2_shape()
    surface = smooth_blunt_waverider(sharp, 8.0, 1.4, 10 / 300)
    for mach, low, high in ((8.0, 0.0, 3.0), (4.0, 2.0, 4.0)):
        loads = []
        for alpha in (low, high):
            body, x_start, _ = marching_setup(surface, mach, 1.4, alpha)
            load = _theory(surface, flow, mach, 1.4, alpha, x_start, body.x_end) / (0.7 * mach**2)
            normal, nose_down = SU2[mach, alpha]
            assert np.isclose(-load[3] / load[1], nose_down / normal, atol=0.1)  # 1% of the length
            loads.append((load[1], -load[3], normal, nose_down))
        change = np.diff(loads, axis=0)[0]
        assert np.isclose(change[1] / change[0], change[3] / change[2], atol=0.1)


# Wind tunnel

@pytest.mark.parametrize("mach, measured", [  # angle: (CL, Cm)
    (2.3, {4: (0.178, 0.0161), 8: (0.298, 0.0265)}), (3.5, {4: (0.131, 0.0106), 8: (0.222, 0.0185)}),
    (4.0, {4: (0.117, 0.0091), 8: (0.200, 0.0165)}), (4.63, {4: (0.107, 0.0081), 8: (0.186, 0.0152)})])
def test_centre_of_pressure_and_neutral_point_in_the_tunnel(mach_4, mach, measured):  # noqa: F811
    """
    NASA TP-3559, Fig. 27(a), the straight-wing Mach 4 waverider of
    test_off_design_aerodynamics: moments about 69.3% of the length (Table 3).
    Lift is from NASA-TM-109739, Fig. 5.16. Nothing was fitted to these data.
    Their height is not given; ours is at the nose. The drag in the normal
    force is ours, and is at most 3% of it.
    """
    surface, flow = mach_4
    points = []
    for alpha, (CL, Cm) in measured.items():
        ours = analyze(surface, tunnel(mach), flow, alpha)
        a = np.radians(alpha)
        CN = CL * np.cos(a) + ours["CD"] * np.sin(a)
        assert np.isclose(ours["x_cp"], 0.693 - Cm / CN, atol=0.01)
        points.append((CN, Cm))
    (n0, m0), (n1, m1) = points
    x_neutral = 0.693 - (m1 - m0) / (n1 - n0)
    ours = pitch(surface, tunnel(mach), flow, 6.0, cg=(0.693, 0.0), step=2.0)
    assert np.isclose(ours["x_neutral"], x_neutral, atol=0.02)
    assert ours["static_margin"] < 0  # "longitudinally unstable at all Mach numbers studied", about this point


def test_mach_6_model_of_another_design_method():
    """
    AIAA 98-0682: planform from Fig. 5(a), CL, CD and Cm about the nose from
    Fig. 6. That model joins many cone flows and has an expanding upper
    surface; ours is cut from one cone with the same planform and lower angle.
    Ours lies 3 to 4.5% of the length too far aft. Part of that can be the height
    of their reference point, which is not given: 0.1 lengths down is worth 0.02.
    """
    x, z = np.transpose([(0, 0), (0.0085, 0.0167), (0.062, 0.044), (0.115, 0.061), (0.611, 0.167), (1, 0.347)])
    theta_s = ConicalFlowAnalyzer(6.0, 1.4).shock_angle(np.radians(12.5))
    span = z[-1] * np.linspace(0, 1, 41)**1.3
    x_edge = 2 / 3 + np.interp(span, z, x)  # the nose at 0.4 of the shock radius at the base
    edge = np.column_stack([x_edge, -np.sqrt((x_edge * np.tan(theta_s))**2 - span**2), span])
    surface = build_lower_surface(6.0, 1.4, theta_s, 0.4572 * edge, 25)
    keel = surface.grid[0]
    assert np.isclose(np.degrees(np.arctan2(keel[0, 1] - keel[-1, 1], np.ptp(keel[:, 0]))), 11.1, atol=0.3)
    T = 500 / (1 + 0.2 * 6**2)
    condition = FlightCondition(6.0, 2e6 / 0.3048 * viscosity(T) / (6 * np.sqrt(1.4 * R_AIR * T)) * R_AIR * T, T,
                                T_wall=320)
    flow = flow_of(surface, 6.0)
    for alpha, CL, CD, Cm in ((0.4, 0.118, 0.0247, -0.0763), (4.7, 0.194, 0.053, -0.127), (9, 0.280, 0.0973, -0.186)):
        CN = CL * np.cos(np.radians(alpha)) + CD * np.sin(np.radians(alpha))
        assert 0.03 < analyze(surface, condition, flow, alpha)["x_cp"] + Cm / CN < 0.045


# Bookkeeping and the optimizer

def test_pitch_is_consistent():
    surface, flow = su2_shape()
    condition = FlightCondition.at_altitude(8.0, 30e3)
    balanced = pitch(surface, condition, flow, 2.0)
    assert np.isclose(balanced["Cm_cg"], 0, atol=1e-12)
    assert np.isclose(balanced["y_cg"], balanced["y_centroid"])
    # Slope of the moment about a fixed point, taken directly
    x, y = 0.55, -0.03
    fixed = pitch(surface, condition, flow, 2.0, cg=(x, y))
    moments = [r["Cm"] + x * r["CN"] - y * r["CA"] for r in (analyze(surface, condition, flow, a) for a in (1.5, 2.5))]
    assert np.isclose(fixed["Cm_cg_alpha"], np.diff(moments)[0] / np.radians(1))
    assert fixed["static_margin"] > 0 > fixed["Cm_cg_alpha"]
    uniform = pitch(surface, condition, flow, 2.0, cg="centroid")
    assert uniform["x_cg"] == uniform["x_centroid"]
    assert uniform["static_margin"] < -0.08  # a uniform density is far too tail-heavy


DESIGN = FlightCondition.at_altitude(8.0, 30e3)
SIZE = {"volumetric_efficiency": (0.15, None), "span_to_length": (None, 0.8)}


def test_optimizer_moves_the_neutral_point_aft():
    free = optimize_waverider(DESIGN, np.radians(7), 10.0, starts=[START], **QUICK, limits=SIZE, cg=(0.6, -0.03))
    held = optimize_waverider(DESIGN, np.radians(7), 10.0, starts=[START], **QUICK, cg=(0.64, -0.03),
                              limits={**SIZE, "static_margin": (0, None)})
    assert free.performance["x_neutral"] < 0.63
    assert held.performance["x_neutral"] > 0.639
    assert 0.94 < held.performance["L_D"] / free.performance["L_D"] < 1


def test_stability_limits_hold_on_every_leg():
    legs = [Leg(DESIGN, alpha_deg=2.0), Leg(FlightCondition.at_altitude(5.0, 24e3), alpha_deg=4.0)]
    best = optimize_waverider(DESIGN, np.radians(7), 10.0, starts=[START], **QUICK, legs=legs, cg=(0.63, -0.03),
                              limits={**SIZE, "static_margin": (0, None)})
    assert len(best.legs) == 2
    assert min(leg["static_margin"] for leg in best.legs) > -1.1e-3
    assert [leg["alpha_deg"] for leg in best.legs] == [2.0, 4.0]
