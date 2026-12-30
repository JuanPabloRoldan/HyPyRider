import numpy as np
import pytest

from hypyrider import aerodynamics
from hypyrider.aerodynamics import (
    FlightCondition,
    _edge_force,
    analyze,
    cylinder_pressure,
    stagnation_pressure_coefficient,
)
from hypyrider.blunt_leading_edge import blunt_leading_edge
from hypyrider.leading_edge import leading_edge_from_planform
from hypyrider.optimizer import optimize_waverider
from hypyrider.waverider_geometry import build_lower_surface

M, GAMMA, THETA_S = 8.0, 1.4, np.radians(14)
CONDITION = FlightCondition.at_altitude(M, 30000)


def sharp_surface(n=81):
    z = np.linspace(0, 2, n)
    return build_lower_surface(M, GAMMA, THETA_S, leading_edge_from_planform(-1 - 0.1 * z**2, z, THETA_S), 40)


def test_a_small_radius_returns_the_sharp_vehicle():
    sharp = analyze(sharp_surface(), CONDITION)
    blunt = analyze(blunt_leading_edge(sharp_surface(), 1e-7), CONDITION)
    for name in ("CL", "CD", "length", "span", "planform_area", "volume"):
        assert np.isclose(blunt[name], sharp[name], rtol=1e-4), name


def test_the_edge_joins_both_surfaces():
    sharp, radius = sharp_surface(), 0.005
    blunt = blunt_leading_edge(sharp, radius, n_arc=200)
    edge, n = blunt.edge[:-1], len(blunt.edge) - 1
    assert np.allclose(blunt.edge[:, 0], blunt.grid[:, 0], atol=1e-12)
    # The upper surface is still the freestream sheet through the sharp edge
    assert np.allclose(edge[:, -1, 1:], sharp.grid[:n, 0, 1:], atol=1e-9)
    # and the lower surface is still made of the same streamlines
    for new, old in zip(blunt.grid[:n], sharp.grid[:n]):
        assert np.allclose(new[:, 1], np.interp(new[:, 0], old[:, 0], old[:, 1]), atol=2e-5)
    # No kink where the edge meets them
    around = np.diff(edge, axis=1)
    along = np.gradient(edge, axis=0)
    for k, stream in ((0, blunt.grid[:n, 1] - blunt.grid[:n, 0]), (-1, np.array([1.0, 0, 0]))):
        normal = np.cross(around[:, k], along[:, k])[1:-1]
        stream = np.broadcast_to(stream, (n, 3))[1:-1]
        sine = np.sum(normal * stream, axis=1) / np.linalg.norm(normal, axis=1) / np.linalg.norm(stream, axis=1)
        assert np.degrees(np.abs(sine).max()) < 0.7


def test_removed_volume_matches_the_corner_cut_off_a_wedge():
    """A circle in a corner of angle w leaves out R^2 (cot(w/2) - (pi - w)/2)."""
    sharp, radius = sharp_surface(321), 0.002
    removed = analyze(sharp, CONDITION)["volume"] - analyze(blunt_leading_edge(sharp, radius), CONDITION)["volume"]
    points, axis = sharp.grid[:, 0], np.array([1.0, 0, 0])
    tangent = np.diff(points, axis=0)
    step = np.linalg.norm(tangent, axis=1)
    tangent /= step[:, None]
    stream = (sharp.grid[:, 1] - sharp.grid[:, 0])[:-1]
    upper, lower = (np.cross(tangent, v) for v in (np.broadcast_to(axis, tangent.shape), stream))
    cosine = np.sum(upper * lower, axis=1) / np.linalg.norm(upper, axis=1) / np.linalg.norm(lower, axis=1)
    w = np.arccos(cosine)
    corner = radius**2 * (1 / np.tan(w / 2) - (np.pi - w) / 2)
    assert np.isclose(removed, 2 * np.sum(corner * step), rtol=0.02)


def test_too_large_a_radius_raises():
    with pytest.raises(ValueError):
        blunt_leading_edge(sharp_surface(), 1.0)


def cylinder(sweep, wedge, radius=0.1, length=1.0, n_arc=400):
    """Part of a cylinder with sweep, from the lower to the upper surface of a wedge."""
    tau = np.linspace(-(0.5 * np.pi - wedge), 0.5 * np.pi, n_arc + 1)
    around = np.column_stack([-np.cos(tau) * np.cos(sweep), np.sin(tau), np.cos(tau) * np.sin(sweep)])
    along = np.array([np.sin(sweep), 0, np.cos(sweep)])
    return radius * around + np.linspace(0, length, 3)[:, None, None] * along


@pytest.mark.parametrize("sweep_deg, wedge_deg", [(0, 0), (60, 15), (75, 25)])
def test_edge_force_matches_the_closed_form(sweep_deg, wedge_deg, monkeypatch):
    """With modified Newtonian pressure, the integrals of NASA CR-189586, Eqs. (12), (13) and (18)."""
    monkeypatch.setattr(aerodynamics, "cylinder_pressure",
                        lambda phi, floor: (floor + (1 - floor) * np.cos(phi)**2, None))
    sweep, wedge, radius = np.radians(sweep_deg), np.radians(wedge_deg), 0.1
    Cp = stagnation_pressure_coefficient(M * np.cos(sweep))
    force = _edge_force(cylinder(sweep, wedge, radius), CONDITION)
    drag = Cp / 3 * np.cos(sweep)**3 * (2 + np.cos(wedge) * (np.sin(wedge)**2 + 2)) * radius
    lift = -Cp / 3 * np.cos(sweep)**2 * np.sin(wedge)**3 * radius
    assert np.isclose(force[0], drag, rtol=1e-4)
    assert np.isclose(force[1], lift, atol=1e-4 * drag)


def stagnation_floor(M_normal):
    return 1 / (1 + 0.7 * M_normal**2 * stagnation_pressure_coefficient(M_normal))


@pytest.mark.parametrize("M_normal, measured", [
    (3.94, (6.54, 6.18, 5.17, 3.80, 2.48, 1.43, 0.75)),
    (3.90 * np.cos(np.radians(30)), (5.05, 4.77, 3.97, 2.80, 1.85, 1.08, 0.60)),
])
def test_against_measured_pressure_around_a_cylinder(M_normal, measured):
    """
    NACA RM A55H31, Table II (sweep 0 and 30 deg), every 15 deg. Newtonian
    pressure is up to 0.11 low. The unswept data stay up to 0.036 above ours;
    so do they above our Euler solution, at this low Reynolds number.
    """
    ratio, _ = cylinder_pressure(np.radians(np.arange(0, 91, 15)), stagnation_floor(M_normal))
    assert np.allclose(ratio, np.array(measured) / measured[0], atol=0.037)


def test_slope_of_the_pressure():
    phi = np.linspace(0.1, 1.5, 15)
    for floor in (0.005, 0.1, 0.4):
        ahead, behind = (cylinder_pressure(phi + step, floor)[0] for step in (1e-5, -1e-5))
        assert np.allclose(cylinder_pressure(phi, floor)[1], (behind - ahead) / 2e-5, atol=1e-6)


def test_against_measured_cylinders():
    """
    Penland, NACA TN 3861: stagnation pressure coefficient of 1.81 normal to a
    Mach 6.86 flow (text), and pressure drag coefficients read from Fig. 17,
    which are nearly the same at a cross-flow Mach number of 3.45.
    """
    assert np.isclose(stagnation_pressure_coefficient(6.86), 1.81, rtol=0.01)
    for sweep, measured in ((0, 1.26), (np.radians(90 - 30.2), 1.26)):
        flow = FlightCondition(6.86, 1000.0, 200.0)
        force = _edge_force(cylinder(sweep, 0, radius=0.5), flow)
        normal_force = force[0] / np.cos(sweep)  # and per unit of cross-flow dynamic pressure:
        assert np.isclose(normal_force / np.cos(sweep)**2, measured, rtol=0.035)


def test_optimizer_with_a_blunt_edge():
    quick = {"n_points": 17, "n_steps": 12, "max_iterations": 100, "starts": [(0.24, 0.75, 0.08, 0.07, 0.04)],
             "limits": {"volumetric_efficiency": (0.18, None), "span_to_length": (None, 0.6)}}
    sharp = optimize_waverider(CONDITION, np.radians(7), 10.0, **quick).performance
    blunt = optimize_waverider(CONDITION, np.radians(7), 10.0, edge_radius=0.01, **quick)
    assert blunt.surface.edge is not None
    assert 0 < blunt.performance["CD_edge"] < blunt.performance["CD_pressure"]
    assert blunt.performance["L_D"] < sharp["L_D"]


def test_triangles_include_the_edge():
    blunt = blunt_leading_edge(sharp_surface(), 0.01)
    tri = blunt.triangles()
    area = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    # Seen from the front, the lower surface and the edge fill the base
    assert np.isclose(-2 * area[:, 0].sum(), analyze(blunt, CONDITION)["base_area"], rtol=1e-3)
