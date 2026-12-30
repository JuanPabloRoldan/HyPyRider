import numpy as np
import pytest

from hypyrider.oblique_shock_solver import ObliqueShockSolver
from hypyrider.off_design_flow import OffDesignFlow, cone_curve, wedge_curves

THETA_S = np.radians(20)

# Sims, NASA SP-3004 (1964), Table 2: surface p / p_inf on cones, gamma = 1.4
CONE_ANGLES = [2.5, 5, 10, 15, 20, 30]
SIMS = {
    2: [1.0302014, 1.0950480, 1.2924832, 1.5662549, 1.9114873, 2.8063347],
    6: [1.1750571, 1.5449088, 2.8100784, 4.7885278, 7.4492676, 14.528819],
    10: [1.4015141, 2.3102668, 5.6691937, 11.084206, 18.425183, 38.007060],
    20: [2.3107823, 5.6980529, 18.928672, 40.511555, 69.827597, 148.05417],
}


def point(ray, azimuth=0.0, x=5.0):
    """Surface point on a ray, at an azimuth from the lower centreline."""
    w = x * np.tan(ray)
    return [[x, -w * np.cos(azimuth), w * np.sin(azimuth)]]


@pytest.mark.parametrize("M", SIMS)
def test_cone_pressure_matches_sims_tables(M):
    Cp, _ = cone_curve(float(M), 1.4)
    assert np.allclose(1 + 0.7 * M**2 * Cp(np.radians(CONE_ANGLES)), SIMS[M], rtol=2e-4)


@pytest.mark.parametrize("M, gamma", [(10, 1.2), (6, 1.4)])
def test_design_point_returns_the_exact_conical_flow(M, gamma):
    f = OffDesignFlow(M, gamma, THETA_S)
    table = f.table
    rays = table["Theta (radians)"].values[::20]
    edge = f.edge_conditions(np.concatenate([point(r, azimuth=0.7) for r in rays]), M)
    shock = ObliqueShockSolver(gamma).calculate_post_shock_conditions(M, THETA_S)
    p_exact = shock["P2_P1"] * table["P/P0"].values[::20] / table["P/P0"].values[-1]
    assert np.allclose(edge["p_ratio"], p_exact, rtol=1e-5)
    assert np.allclose(edge["Mach"], table["Mach"].values[::20], rtol=1e-4)


@pytest.mark.parametrize("M", [6, 8, 15])
def test_cone_surface_is_exact_at_other_mach_numbers(M):
    """The streamlines close in on the design cone, where Cp is that of the cone itself."""
    f = OffDesignFlow(10, 1.4, THETA_S)
    cone = f.ray[0]
    Cp, _ = cone_curve(float(M), 1.4)
    assert np.isclose(f.edge_conditions(point(cone), M)["Cp"][0], Cp(cone), rtol=1e-4)


@pytest.mark.parametrize("M", [6, 8, 15])
@pytest.mark.parametrize("alpha", [-3, 0, 5])
def test_centreline_leading_edge_is_an_oblique_shock(M, alpha):
    """There the edge is unswept, so the oblique shock relations are exact."""
    f = OffDesignFlow(10, 1.4, THETA_S)
    edge = f.edge_conditions(point(THETA_S), M, alpha)
    solver = ObliqueShockSolver(1.4)
    delta = solver.calculate_flow_deflection_angle(10, THETA_S) + np.radians(alpha)
    angles = np.linspace(np.arcsin(1 / M) + 1e-6, np.radians(50), 200001)
    shock = solver.calculate_post_shock_conditions(
        M, np.interp(delta, solver.calculate_flow_deflection_angle(M, angles), angles))
    assert np.isclose(edge["p_ratio"][0], shock["P2_P1"], rtol=1e-4)
    assert np.isclose(edge["Mach"][0], shock["M2"], rtol=1e-4)
    assert np.isclose(edge["T_ratio"][0], shock["T2_T1"], rtol=1e-4)


def test_incidence_matters_most_on_the_centreline():
    f = OffDesignFlow(10, 1.4, THETA_S)
    ray = np.radians(18.5)
    base, centre, side = (f.edge_conditions(point(ray, az), 10, a)["Cp"][0]
                          for az, a in ((0, 0), (0, 3), (np.radians(60), 3)))
    assert base < side < centre


def test_flow_outside_the_method_is_rejected():
    f = OffDesignFlow(10, 1.4, THETA_S)
    for M, alpha in ((0.8, 0), (10, -45), (10, 60)):
        with pytest.raises(ValueError):
            f.edge_conditions(point(THETA_S), M, alpha)


def test_wedge_curves_end_at_detachment():
    # The largest deflection satisfies d(delta)/d(theta_s) = 0
    _, _, largest = wedge_curves(6.0, 1.4)
    angles = np.linspace(np.radians(12), np.radians(85), 100001)
    assert np.isclose(largest, ObliqueShockSolver(1.4).calculate_flow_deflection_angle(6, angles).max(), rtol=1e-4)
