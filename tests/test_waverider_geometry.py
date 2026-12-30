import numpy as np
import pytest

from hypyrider.leading_edge import leading_edge_from_planform, read_leading_edge
from hypyrider.lower_surface_pressure_solver import SurfaceMeshAnalyzer
from hypyrider.waverider_geometry import build_lower_surface


def planform(n):
    """A shape that is not in the repo: flat centre, drooped tip."""
    z = np.linspace(0, 2, n)
    return -1 - 0.1 * z**2, z


def surface(M1=10.0, gamma=1.2, theta_s_deg=20.0, n=9, n_steps=16):
    theta_s = np.radians(theta_s_deg)
    return build_lower_surface(M1, gamma, theta_s, leading_edge_from_planform(*planform(n), theta_s), n_steps)


def interp(s, theta, column):
    return np.interp(theta, s.flow_table["Theta (radians)"], s.flow_table[column])


def ray_angle(points):
    return np.arctan2(np.hypot(points[..., 1], points[..., 2]), points[..., 0])


def stream_function_error(s):
    """
    Worst relative error in r along any streamline, against the exact result.

    Continuity in conical flow, 2 rho V_r sin(t) + d(rho V_theta sin(t))/dt = 0,
    makes r^2 rho V_theta sin(t) constant on a streamline. It involves the
    density, which the tracer never uses, so this is an independent check.
    """
    theta = ray_angle(s.grid)
    psi = np.sum(s.grid**2, axis=-1) * interp(s, theta, "rho/rho0") * interp(s, theta, "V_theta") * np.sin(theta)
    return np.abs(np.sqrt(psi / psi[:, :1]) - 1).max()


@pytest.mark.parametrize("M1, gamma, theta_s_deg", [(10, 1.2, 20), (6, 1.4, 15), (20, 1.4, 12)])
def test_every_point_satisfies_exact_stream_function(M1, gamma, theta_s_deg):
    assert stream_function_error(surface(M1, gamma, theta_s_deg, n_steps=50)) < 1e-5


def test_tracing_error_falls_at_fourth_order():
    coarse, fine = (stream_function_error(surface(n_steps=n)) for n in (8, 16))
    assert coarse / fine > 2**3.5


def test_streamlines_run_evenly_to_the_base():
    """A last point moved onto the base would break the even spacing in ln(x)."""
    leading_edge = read_leading_edge("data/leading_edge_m10_20deg.nmb")
    grid = build_lower_surface(10, 1.2, np.radians(20), leading_edge).grid
    assert np.allclose(grid[:, 0], leading_edge)
    assert np.all(grid[:, -1, 0] == leading_edge[:, 0].max())
    steps = np.diff(np.log(grid[:-1, :, 0]), axis=1)
    assert np.allclose(steps, steps[:, :1], rtol=1e-6)
    assert np.all(np.diff(np.hypot(grid[:-1, :, 1], grid[:-1, :, 2]), axis=1) > 0)


def test_leading_edge_off_the_shock_is_rejected():
    with pytest.raises(ValueError):
        build_lower_surface(10, 1.2, np.radians(20), [[0.5, -0.1, 0], [1, -0.1, 0.3]])


def test_streamline_file(tmp_path):
    s = surface(n=3, n_steps=4)
    s.write_streamlines(tmp_path / "s.dat")
    lines = (tmp_path / "s.dat").read_text().split("\n")
    # 2 streamlines of 5 points (the wingtip has none), then 2 joins at each end
    assert [int(n) for n in lines if n and "\t" not in n] == [5, 5, 2, 2, 2, 2]
    assert np.allclose([float(v) for v in lines[5].split()], s.grid[0, -1])


def flow_through_panels(s):
    """Net flow through the panels, as a mean of |V.n| / |V|. Zero on a true stream surface."""
    tri = s.triangles()
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(normal, axis=1)
    centre = tri.mean(axis=1)
    theta = ray_angle(centre)
    radial = centre / np.linalg.norm(centre, axis=1)[:, None]
    w = centre[:, 1:] / np.linalg.norm(centre[:, 1:], axis=1)[:, None]
    tangential = np.column_stack([-np.sin(theta), np.cos(theta)[:, None] * w])
    V = interp(s, theta, "V_r")[:, None] * radial + interp(s, theta, "V_theta")[:, None] * tangential
    return np.sum(np.abs(np.einsum("ij,ij->i", V, normal)) / np.linalg.norm(V, axis=1)) / area.sum()


def test_mesh_converges_to_a_stream_surface():
    coarse = flow_through_panels(surface(n=9, n_steps=8))
    fine = flow_through_panels(surface(n=17, n_steps=16))
    assert fine < 0.6 * coarse  # flat panels: first order in slope
    assert fine < 0.01


def test_normals_point_out_of_the_body_on_both_sides():
    s = surface()
    left, both = s.triangles(), s.triangles(both_sides=True)
    normal = np.cross(both[:, 1] - both[:, 0], both[:, 2] - both[:, 0])
    assert len(both) == 2 * len(left)
    assert np.all(normal[:, 1] < 0)
    assert np.allclose(normal[len(left):], normal[:len(left)] * [1, 1, -1])


def test_stl_feeds_the_pressure_solver(tmp_path, recwarn):
    s = surface()
    s.write_stl(tmp_path / "lower.stl")
    a = SurfaceMeshAnalyzer(str(tmp_path / "lower.stl"))
    a.analyze_mesh([1, 0, 0])
    a.calculate_exact_pressure_coefficients_cell(s.flow_table, {"P0": 1.0}, 0.0, 1.0)
    assert not recwarn.list  # every cell lies between the cone and the shock
    assert np.isclose(a.cell_areas.sum(), 0.5 * np.linalg.norm(
        np.cross(*(s.triangles()[:, k] - s.triangles()[:, 0] for k in (1, 2))), axis=1).sum(), rtol=1e-5)
