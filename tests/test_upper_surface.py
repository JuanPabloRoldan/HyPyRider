import numpy as np
import pytest

from hypyrider.aerodynamics import FlightCondition, analyze
from hypyrider.leading_edge import leading_edge_from_planform
from hypyrider.optimizer import STARTS, leading_edge_from_shape
from hypyrider.upper_surface import ExpansionFlow, build_expansion_surface, freestream_surface, overlap
from hypyrider.waverider_geometry import build_lower_surface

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
    upper = build_expansion_surface(lower, M, GAMMA, 0.4, axis_depth=depth, n_characteristics=80)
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

    expansion, straight = analyze(lower, INVISCID, upper), analyze(lower, INVISCID)
    scale = 0.7 * M**2 * straight["planform_area"]
    assert np.isclose(expansion["planform_area"], straight["planform_area"], rtol=1e-3)
    assert np.isclose((expansion["CD"] - straight["CD"]) * scale, drag, rtol=0.01)
    assert np.isclose((expansion["CL"] - straight["CL"]) * scale, lift, rtol=0.01)


def test_volume_matches_cross_sections():
    lower = lower_surface(161, 160)
    upper = build_expansion_surface(lower, M, GAMMA, 0.4, n_characteristics=80)
    x = lower.grid[..., 0]
    cuts, areas = np.linspace(x.min(), x.max(), 201), []
    for cut in cuts:
        rows = np.flatnonzero(x[:, 0] <= cut)
        (y_low, z_low), (y_up, z_up) = (
            np.array([[np.interp(cut, x[i], s.grid[i, :, c]) for i in rows] for c in (1, 2)]) for s in (lower, upper))
        y, z = np.append(y_low, y_up[::-1]), np.append(z_low, z_up[::-1])
        areas.append(0.5 * abs(y @ np.roll(z, 1) - z @ np.roll(y, 1)))
    volume = analyze(lower, INVISCID, upper)["volume"]
    assert np.isclose(volume, 2 * np.trapezoid(areas, cuts), rtol=2e-3)
    assert volume < analyze(lower, INVISCID)["volume"]


@pytest.mark.parametrize("shape", STARTS)
def test_leading_edge_is_never_behind_the_first_mach_cone(shape):
    points, _ = leading_edge_from_shape(shape, THETA_S, 10.0)
    lower = build_lower_surface(M, GAMMA, THETA_S, points, 25)
    upper = build_expansion_surface(lower, M, GAMMA, 0.15)
    assert np.allclose(upper.grid[:, 0], points)
    assert np.allclose(upper.M[:, 0], M)
    assert upper.M.max() > M + 0.1
    assert np.all(np.diff(upper.M, axis=1)[0] >= 0)
    assert overlap(lower, upper) < 1e-3


def test_drop_sets_the_base_thickness_and_goes_smoothly_to_zero():
    points, _ = leading_edge_from_shape(STARTS[2], THETA_S, 10.0)
    lower = build_lower_surface(M, GAMMA, THETA_S, points, 25)
    straight = analyze(lower, INVISCID)
    half = analyze(lower, INVISCID, build_expansion_surface(lower, M, GAMMA, 0.4))
    assert np.isclose(half["thickness"], 0.6 * straight["thickness"], rtol=1e-3)
    tiny = analyze(lower, INVISCID, build_expansion_surface(lower, M, GAMMA, 1e-6))
    assert np.isclose(tiny["L_D"], straight["L_D"], rtol=1e-5)
    assert np.array_equal(build_expansion_surface(lower, M, GAMMA, 0).grid, freestream_surface(lower, M).grid)


@pytest.mark.parametrize("drop", [-0.1, 0.99, 5])
def test_impossible_drops_raise(drop):
    with pytest.raises(ValueError):
        build_expansion_surface(lower_surface(), M, GAMMA, drop)


def test_triangles_face_up():
    a, b, c = np.moveaxis(build_expansion_surface(lower_surface(), M, GAMMA, 0.3).triangles(both_sides=True), 1, 0)
    assert np.all(np.cross(b - a, c - a)[:, 1] > 0)


def test_a_mesh_that_ends_early_is_refused():
    """An early version extrapolated here, and the optimizer found it: L/D came out above 1e15."""
    theta_s = np.radians(9.95)
    points, _ = leading_edge_from_shape((0.593, 0.595, 0.044, 0.059, 0.045), theta_s, 10.0)
    lower = build_lower_surface(M, GAMMA, theta_s, points, 25)
    for drop in np.linspace(0.9, 1.1, 9):
        try:
            upper = build_expansion_surface(lower, M, GAMMA, drop, n_characteristics=20)
        except ValueError:
            continue
        assert np.all(np.hypot(*np.moveaxis(upper.grid[..., 1:], -1, 0)) <= 1.001 * np.abs(points[:, 1:]).max() * 2)
        assert 5 < analyze(lower, INVISCID, upper)["L_D"] < 50
    with pytest.raises(ValueError):
        build_expansion_surface(lower, M, GAMMA, 1.05, n_characteristics=20)
