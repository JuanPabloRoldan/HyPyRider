import numpy as np
import pytest
from stl import mesh

from hypyrider.conical_flow_analyzer import ConicalFlowAnalyzer
from hypyrider.isentropic_relations_solver import IsentropicRelationsSolver
from hypyrider.lower_surface_pressure_solver import SurfaceMeshAnalyzer
from hypyrider.oblique_shock_solver import ObliqueShockSolver

GAMMA, M1, THETA_S = 1.2, 10.0, np.radians(20)


def analyze(tmp_path, triangles):
    stl = mesh.Mesh(np.zeros(len(triangles), dtype=mesh.Mesh.dtype))
    stl.vectors[:] = triangles
    path = str(tmp_path / "surface.stl")
    stl.save(path)

    shock = ObliqueShockSolver(GAMMA).calculate_post_shock_conditions(M1, THETA_S)
    p2_p0 = IsentropicRelationsSolver(GAMMA).isentropic_relations(shock["M2"])["Static Pressure Ratio (p/p0)"]
    q_inf = 0.5 * GAMMA * M1**2  # p_inf = 1
    a = SurfaceMeshAnalyzer(path)
    a.analyze_mesh([1, 0, 0])
    table = ConicalFlowAnalyzer(M1, GAMMA).tabulate_tm_shock_to_cone(THETA_S)
    a.calculate_exact_pressure_coefficients_cell(table, {"P0": shock["P2_P1"] / p2_p0}, 1.0, q_inf)
    return a, (shock["P2_P1"] - 1) / q_inf, table


def small_cell(theta, slope, size=1e-3):
    """Triangle centred on the ray at angle theta below the axis, inclined at slope to it."""
    along = np.array([np.cos(slope), -np.sin(slope), 0]) * size
    across = np.array([0, 0, size])
    centre = 5 * np.array([np.cos(theta), -np.sin(theta), 0])
    return centre + np.array([along, -0.5 * along + across, -0.5 * along - across])


def test_cell_at_the_shock_gets_the_oblique_shock_pressure(tmp_path):
    """Just behind the shock, Cp follows from the oblique shock relations alone."""
    a, cp_shock, _ = analyze(tmp_path, [small_cell(THETA_S - 1e-6, np.radians(18))])
    assert np.isclose(a.cell_Cp_exact[0], cp_shock, rtol=1e-4)


def test_pressure_depends_on_ray_angle_not_on_slope(tmp_path):
    theta = np.radians(19)
    a, cp_shock, _ = analyze(tmp_path, [small_cell(theta, np.radians(d)) for d in (5, 17, 19)])
    assert np.allclose(a.cell_Cp_exact, a.cell_Cp_exact[0], rtol=1e-6)
    assert a.cell_Cp_exact[0] > cp_shock  # compression continues from shock to cone


def test_cells_outside_the_flow_field_warn(tmp_path):
    with pytest.warns(UserWarning, match="1 of 1 cells"):
        a, cp_shock, _ = analyze(tmp_path, [small_cell(np.radians(21), np.radians(18))])
    assert np.isclose(a.cell_Cp_exact[0], cp_shock, rtol=1e-4)
