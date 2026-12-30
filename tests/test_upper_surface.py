import numpy as np
import pandas as pd
import pytest

from hypyrider.aerodynamics import FlightCondition, _cells, _steepest_descent, analyze, upper_edge_conditions
from hypyrider.aerotherm_export import design_point_trajectory, export_case
from hypyrider.blunt_leading_edge import blunt_leading_edge
from hypyrider.heating import heating
from hypyrider.leading_edge import leading_edge_from_planform
from hypyrider.off_design_flow import OffDesignFlow, flat_upper_surface
from hypyrider.optimizer import STARTS, leading_edge_from_shape
from hypyrider.upper_surface import ExpansionFlow, add_expansion_surface, off_design_upper_conditions, overlap
from hypyrider.waverider_geometry import LowerSurface, UpperSurface, build_lower_surface

M, GAMMA, THETA_S = 8.0, 1.4, np.radians(14)
INVISCID = FlightCondition(M, 1e12, 200.0, transition_reynolds=np.inf)  # a huge Reynolds number


def lower_surface(n=41, n_steps=40):
    z = np.linspace(0, 2, n)
    return build_lower_surface(M, GAMMA, THETA_S, leading_edge_from_planform(-1 - 0.1 * z**2, z, THETA_S), n_steps)


def pressure_ratio(mach, M_inf):
    return ((1 + 0.2 * M_inf**2) / (1 + 0.2 * mach**2))**3.5


def test_against_published_parabolic_boattail():
    """
    NACA TN 2972 (Jack, 1953), "tangent-parabolic" boattail at Mach 2.5:
    r / R = 1 - 0.02719 (x / R)^2, length 2.255 diameters. Drag is 1.27 times
    0.0465 on the largest area (page 4). Pressures are read from Fig. 6 to
    about 0.001. They come from second-order theory, not the full equations.
    """
    length = 2 * 2.255
    flow = ExpansionFlow(2.5, 1.4, 1.0, 0.02719 * length**2, length, n=80)
    x = np.linspace(0, 1, 201)
    r, mach = flow.streamlines([1.0], x[None] * length)
    assert np.allclose(r[0], 1 - 0.02719 * (x * length)**2, atol=1e-4)

    cp = (pressure_ratio(mach[0], 2.5) - 1) / (0.7 * 2.5**2)
    assert np.isclose(np.trapezoid(cp, r[0]**2), 1.27 * 0.0465, rtol=0.02)
    published = [0, 0.0205, 0.039, 0.0535, 0.0645, 0.074, 0.082, 0.085, 0.0848, 0.0823, 0.0777]
    assert np.allclose(-cp[::20], published, atol=0.0045)


@pytest.mark.parametrize("M_inf", [4, 8, 12])
def test_large_radius_gives_prandtl_meyer_flow(M_inf):
    """Exact: the Prandtl-Meyer angle grows by as much as the wall turns, here 9 degrees."""
    def nu(m):
        return np.sqrt(6) * np.arctan(np.sqrt((m**2 - 1) / 6)) - np.arctan(np.sqrt(m**2 - 1))

    errors = []
    for n in (40, 80, 160):
        flow = ExpansionFlow(M_inf, 1.4, 1e6, 0.08, 1.0, n)
        k = np.arange(1, flow.last_wall + 1)
        errors.append(np.abs(nu(flow.M[k, k]) - nu(M_inf) + flow.theta[k, k]).max())
    print(errors)
    assert errors[2] < 1e-4
    assert errors[1] / errors[2] > 3


def test_mass_is_conserved_to_second_order():
    errors = [ExpansionFlow(M, GAMMA, 1.0, 0.3, 3.0, n).mass_error for n in (20, 40, 80)]
    assert errors[2] < 5e-4
    assert errors[0] / errors[1] > 3 and errors[1] / errors[2] > 3


def test_pressure_forces_match_the_momentum_of_the_flow_leaving():
    """
    The force on the expansion surface from a control volume bounded by it, the
    first Mach cone and the base plane, which never sees the surface pressure.
    """
    lower = lower_surface(81, 80)
    depth = 1.5
    vehicle = add_expansion_surface(lower, M, GAMMA, 0.4, axis_depth=depth, n_characteristics=80)
    leading_edge = lower.grid[:, 0]
    axis = leading_edge[0, 1] - depth
    radius = np.hypot(leading_edge[:, 1] - axis, leading_edge[:, 2])
    azimuth = np.arctan2(leading_edge[:, 2], leading_edge[:, 1] - axis)

    start = np.max(leading_edge[:, 0] - (radius - radius.min()) * np.sqrt(M**2 - 1))
    length = lower.grid[0, -1, 0] - start
    drop = 0.4 * (leading_edge[0, 1] - lower.grid[0, -1, 1])
    flow = ExpansionFlow(M, GAMMA, radius.min(), drop, length, 80)
    outer = radius.min() + length * flow.tan_mu
    f = np.linspace(0, 1, 201)
    inflow = np.minimum(radius, outer)[:, None] * (1 - f) + outer * f

    def over_base(function):
        values = []
        for line in inflow:
            dx = 1e-3 * length
            r, mach = flow.streamlines(line, np.broadcast_to([length - dx, length], (len(line), 2)))
            slope, r, mach = (r[:, 1] - r[:, 0]) / dx, r[:, 1], mach[:, 1]
            p = pressure_ratio(mach, M)
            speed = mach * p**(1 / 7)  # over the freestream speed of sound
            u = speed / np.sqrt(1 + slope**2)
            values.append(np.trapezoid(function(p, 1.4 * p**(5 / 7), u, u * slope) * r, r))
        return np.array(values)

    drag = 2 * np.trapezoid(over_base(lambda p, rho, u, v: rho * u * (M - u) - (p - 1)), azimuth)
    lift = 2 * np.trapezoid(over_base(lambda p, rho, u, v: -rho * u * v) * np.cos(azimuth), azimuth)

    expansion, straight = analyze(vehicle, INVISCID), analyze(lower, INVISCID)
    scale = 0.7 * M**2 * straight["planform_area"]
    assert np.isclose(expansion["planform_area"], straight["planform_area"], rtol=1e-3)
    assert np.isclose((expansion["CD"] - straight["CD"]) * scale, drag, rtol=0.01)
    assert np.isclose((expansion["CL"] - straight["CL"]) * scale, lift, rtol=0.01)


def test_volume_matches_cross_sections():
    lower = lower_surface(161, 160)
    vehicle = add_expansion_surface(lower, M, GAMMA, 0.4, n_characteristics=80)
    x = lower.grid[..., 0]
    cuts, areas = np.linspace(x.min(), x.max(), 201), []
    for cut in cuts:
        rows = np.flatnonzero(x[:, 0] <= cut)
        (y_low, z_low), (y_up, z_up) = (np.array([[np.interp(cut, x[i], grid[i, :, c]) for i in rows] for c in (1, 2)])
                                        for grid in (lower.grid, vehicle.upper.grid))
        y, z = np.append(y_low, y_up[::-1]), np.append(z_low, z_up[::-1])
        areas.append(0.5 * abs(y @ np.roll(z, 1) - z @ np.roll(y, 1)))
    volume = analyze(vehicle, INVISCID)["volume"]
    assert np.isclose(volume, 2 * np.trapezoid(areas, cuts), rtol=2e-3)
    assert volume < analyze(lower, INVISCID)["volume"]


@pytest.mark.parametrize("shape", STARTS)
def test_leading_edge_is_never_behind_the_first_mach_cone(shape):
    points, _ = leading_edge_from_shape(shape, THETA_S, 10.0)
    lower = build_lower_surface(M, GAMMA, THETA_S, points, 25)
    vehicle = add_expansion_surface(lower, M, GAMMA, 0.15)
    assert np.allclose(vehicle.upper.grid[:, 0], points)
    assert np.allclose(vehicle.upper.M[:, 0], M)
    assert vehicle.upper.M.max() > M + 0.1
    assert np.all(np.diff(vehicle.upper.M, axis=1)[0] >= 0)
    assert overlap(vehicle) < 1e-3


def test_drop_sets_the_base_thickness_and_goes_smoothly_to_zero():
    points, _ = leading_edge_from_shape(STARTS[2], THETA_S, 10.0)
    lower = build_lower_surface(M, GAMMA, THETA_S, points, 25)
    straight = analyze(lower, INVISCID)
    half = analyze(add_expansion_surface(lower, M, GAMMA, 0.4), INVISCID)
    assert np.isclose(half["thickness"], 0.6 * straight["thickness"], rtol=1e-3)
    tiny = analyze(add_expansion_surface(lower, M, GAMMA, 1e-6), INVISCID)
    assert np.isclose(tiny["L_D"], straight["L_D"], rtol=1e-5)
    assert add_expansion_surface(lower, M, GAMMA, 0).upper is None


@pytest.mark.parametrize("drop", [-0.1, 0.99, 5])
def test_impossible_drops_raise(drop):
    with pytest.raises(ValueError):
        add_expansion_surface(lower_surface(), M, GAMMA, drop)


def test_triangles_face_up():
    a, b, c = np.moveaxis(add_expansion_surface(lower_surface(), M, GAMMA, 0.3).upper.triangles(both_sides=True), 1, 0)
    assert np.all(np.cross(b - a, c - a)[:, 1] > 0)


def test_a_mesh_that_ends_early_is_refused():
    """An early version extrapolated here, and the optimizer found it: L/D came out above 1e15."""
    theta_s = np.radians(9.95)
    points, _ = leading_edge_from_shape((0.593, 0.595, 0.044, 0.059, 0.045), theta_s, 10.0)
    lower = build_lower_surface(M, GAMMA, theta_s, points, 25)
    for drop in np.linspace(0.9, 1.1, 9):
        try:
            vehicle = add_expansion_surface(lower, M, GAMMA, drop, n_characteristics=20)
        except ValueError:
            continue
        assert np.abs(vehicle.upper.grid[..., 1:]).max() < 1.001 * np.abs(points[:, 1:]).max()
        assert 5 < analyze(vehicle, INVISCID)["L_D"] < 50
    with pytest.raises(ValueError):
        add_expansion_surface(lower, M, GAMMA, 1.05, n_characteristics=20)


def blunt_vehicle(drop, radius=0.005):
    return add_expansion_surface(blunt_leading_edge(lower_surface(81, 40), radius), M, GAMMA, drop)


def test_it_joins_a_blunt_leading_edge():
    blunt = blunt_vehicle(0.3)
    assert np.allclose(blunt.upper.grid[:, 0], blunt.edge[:, -1], atol=1e-12)
    assert np.allclose(blunt.upper.M[:, 0], M)
    # No kink: the surface leaves the cylinder along the freestream
    first = blunt.upper.grid[:-1, 1] - blunt.upper.grid[:-1, 0]
    assert np.all(np.abs(first[:, 1:]) < 0.02 * first[:, :1])


def test_a_tiny_radius_returns_the_sharp_expansion_vehicle():
    sharp = analyze(add_expansion_surface(lower_surface(81, 40), M, GAMMA, 0.3), INVISCID)
    blunt = analyze(blunt_vehicle(0.3, 1e-7), INVISCID)
    for name in ("CL", "CD", "planform_area", "volume", "base_area"):
        assert np.isclose(blunt[name], sharp[name], rtol=1e-3), name


def test_blunt_edge_and_expansion_change_the_forces_independently():
    """The edge drag does not depend on the upper surface, and the other forces barely depend on the edge."""
    straight, expansion = (analyze(blunt_vehicle(drop), INVISCID) for drop in (0, 0.3))
    assert np.isclose(straight["CD_edge"], expansion["CD_edge"], rtol=1e-3)
    sharp = [analyze(add_expansion_surface(lower_surface(81, 40), M, GAMMA, drop), INVISCID) for drop in (0, 0.3)]
    assert np.isclose(expansion["CL"] - straight["CL"], sharp[1]["CL"] - sharp[0]["CL"], rtol=0.05)


def test_volume_of_a_blunt_expansion_vehicle_closes():
    blunt = blunt_vehicle(0.3)
    volume = analyze(blunt, INVISCID)["volume"]
    lost = analyze(blunt_vehicle(0), INVISCID)["volume"] - volume
    # The same loss from the area between the two upper surfaces, column by column
    grid = blunt.upper.grid
    x, z = grid[..., 0], grid[..., 2]
    cell = 0.5 * np.abs((x[1:, 1:] - x[:-1, :-1]) * (z[1:, :-1] - z[:-1, 1:])
                        - (x[1:, :-1] - x[:-1, 1:]) * (z[1:, 1:] - z[:-1, :-1]))
    y_edge = np.interp(z, blunt.edge[:, -1, 2], blunt.edge[:, -1, 1])
    drop = y_edge - grid[..., 1]
    mean = 0.25 * (drop[:-1, :-1] + drop[:-1, 1:] + drop[1:, :-1] + drop[1:, 1:])
    assert np.isclose(lost, 2 * np.sum(mean * cell), rtol=0.01)


def test_rounding_the_edge_afterwards_is_refused():
    with pytest.raises(ValueError, match="first"):
        blunt_leading_edge(add_expansion_surface(lower_surface(), M, GAMMA, 0.3), 0.005)


def test_heating_uses_the_flow_on_the_expansion_surface():
    condition = FlightCondition.at_altitude(M, 30000)
    straight, expansion = (heating(blunt_vehicle(drop), condition) for drop in (0, 0.3))
    for region in ("lower", "leading_edge", "nose"):
        a, b = (t[t["region"] == region].reset_index(drop=True) for t in (straight, expansion))
        pd.testing.assert_frame_equal(a, b)
    a, b = (t[t["region"] == "upper"].reset_index(drop=True) for t in (straight, expansion))
    assert b["p_w_Pa"].min() < 0.9 * condition.p and b["p_w_Pa"].max() <= 1.0001 * condition.p
    last = b["cell"] == b["cell"].max()
    assert np.all(b["CH0_kg_m2_s"][last & (b["strip"] < 40)] < 0.95 * a["CH0_kg_m2_s"][last & (b["strip"] < 40)].values)


def test_forces_need_the_design_point():
    vehicle = blunt_vehicle(0.3)
    for use in (analyze, heating):
        with pytest.raises(ValueError, match="built for Mach 8"):
            use(vehicle, FlightCondition.at_altitude(7.0, 30000))


# Away from the design point

def strip(radius, drop, n=60):
    """A narrow strip of the expansion wall itself, of length 1, as the upper surface of a vehicle."""
    x = np.linspace(0, 1, n + 1)
    r, mach = ExpansionFlow(M, GAMMA, radius, drop, 1.0, 80).streamlines(np.full(2, radius), np.tile(x, (2, 1)))
    azimuth = np.array([[0.0], [0.01]])
    grid = np.stack([np.tile(x, (2, 1)), r * np.cos(azimuth), r * np.sin(azimuth)], axis=-1)
    return LowerSurface(grid, None, upper=UpperSurface(grid, mach, r)), 0.5 * (x[1:] + x[:-1])


def test_off_design_flow_is_the_design_flow_at_the_design_point():
    vehicle, condition = blunt_vehicle(0.3), FlightCondition.at_altitude(M, 30000)
    for ours, design in zip(off_design_upper_conditions(vehicle, condition), upper_edge_conditions(vehicle, condition)):
        assert np.allclose(ours, design, rtol=1e-9)


@pytest.mark.parametrize("mach", [4.0, 12.0])
@pytest.mark.parametrize("alpha", [-5.0, 0.0, 4.0])
def test_off_design_flow_on_a_planar_expansion(mach, alpha):
    """
    Exact shock-expansion theory on a parabolic wall that turns by up to 4.6
    degrees: a shock or an expansion through the incidence at the leading edge,
    then a simple wave that turns with the wall.
    """
    vehicle, x = strip(1e5, 0.04)
    p, T, M_edge = off_design_upper_conditions(vehicle, FlightCondition(mach, 1.0, 1.0), alpha)
    front = flat_upper_surface(mach, GAMMA, alpha)
    for i in (5, 30, 55):
        wall = flat_upper_surface(front["Mach"], GAMMA, np.degrees(np.arctan(0.08 * x[i])))
        assert np.isclose(M_edge[0, i], wall["Mach"], rtol=2e-3)
        assert np.isclose(p[0, i], front["p_ratio"] * wall["p_ratio"], rtol=0.01)
        assert np.isclose(T[0, i], front["T_ratio"] * wall["T_ratio"], rtol=3e-3)


@pytest.mark.parametrize("mach, radius, drop", [(4, 0.18, 0.03), (5, 0.18, 0.08), (6, 0.3, 0.05), (12, 0.3, 0.05)])
def test_off_design_flow_against_characteristics_at_another_mach_number(mach, radius, drop):
    """The suction summed along a wall made for Mach 8, against the full equations on that wall."""
    vehicle, x = strip(radius, drop)
    p, _, _ = off_design_upper_conditions(vehicle, FlightCondition(mach, 1.0, 1.0))
    _, exact = ExpansionFlow(mach, GAMMA, radius, drop, 1.0, 80).streamlines([radius], x[None])
    ratio = np.sum(1 - p[0]) / np.sum(1 - pressure_ratio(exact[0], mach))
    print(ratio)
    assert 0.95 < ratio < 1.12


def test_off_design_limits_raise():
    vehicle = blunt_vehicle(0.3)
    with pytest.raises(ValueError, match="cannot follow"):
        off_design_upper_conditions(vehicle, FlightCondition(25.0, 1.0, 1.0), 25.0)
    with pytest.raises(ValueError, match="detaches"):
        off_design_upper_conditions(vehicle, FlightCondition(4.0, 1.0, 1.0), -45.0)


def test_heating_and_export_away_from_the_design_point(tmp_path):
    """Turning the upper surface away from the wind cools it. The exported folder calls this flow estimated."""
    vehicle, flow = blunt_vehicle(0.3), OffDesignFlow(M, GAMMA, THETA_S)
    condition = FlightCondition.at_altitude(M, 30000)
    at_design, level, climbing = (table[table["region"] == "upper"] for table in (
        heating(vehicle, condition), heating(vehicle, condition, flow=flow),
        heating(vehicle, condition, flow=flow, alpha_deg=3.0)))
    assert np.allclose(at_design["CH0_kg_m2_s"], level["CH0_kg_m2_s"], rtol=1e-6)
    assert np.all(climbing["CH0_kg_m2_s"] < level["CH0_kg_m2_s"])

    folder = export_case(tmp_path / "case", vehicle, M, design_point_trajectory(M, 30000, 10.0))
    assert "expansion upper surface" in (folder / "case.json").read_text()


# What the inviscid flow leaves out

def test_steepest_descent_is_the_slope_of_the_wall():
    vehicle, _ = strip(0.5, 0.05)
    assert np.isclose(_steepest_descent(_cells(vehicle.upper.grid)[0] * -1), np.degrees(np.arctan(0.1)), rtol=0.02)
    straight = analyze(lower_surface(), INVISCID)
    assert abs(straight["upper_angle"]) < 1e-6
