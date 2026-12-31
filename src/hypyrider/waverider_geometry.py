"""
One path from design inputs to a lower-surface mesh.

    surface = build_lower_surface(M1=10, gamma=1.2, theta_s=np.radians(20), leading_edge=points)
    surface.write_stl("lower.stl")

Coordinates: x is the cone axis, pointing downstream, with the cone vertex at
the origin. The lower surface faces -y. Any length unit works, and the output is
in the unit of the leading-edge points.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from stl import mesh

from hypyrider.conical_flow_analyzer import ConicalFlowAnalyzer


def follow_streamlines(flow_table, points, x_end, n_steps=50, vertex=(0.0, 0.0, 0.0)):
    """
    Follows the streamline through each point to a given x.

    In conical flow the velocity depends only on the ray angle theta from the
    cone vertex, so with r = x / cos(theta) a streamline obeys

        d(theta)/d(ln x) = V_theta cos(theta) / (V_r cos(theta) - V_theta sin(theta))

    RK4 in ln(x) runs from each point to x_end exactly. The flow has no swirl,
    so each streamline stays in its meridional plane.

    Parameters
    ----------
    flow_table : pd.DataFrame
        Output of ConicalFlowAnalyzer.tabulate_tm_shock_to_cone().
    points : array of float
        (n, 3) points between the cone and the shock.
    x_end : float or array of float
        Where to stop, one value or one per point.
    n_steps : int
        Steps along each streamline.
    vertex : array of float
        Vertex of the cone, (3,), or (n, 3) if every point has its own.

    Returns
    -------
    np.ndarray
        (n, n_steps + 1, 3) grid of points.
    """
    vertex = np.broadcast_to(np.asarray(vertex, dtype=float), np.shape(points))
    rays, V_r, V_theta = (flow_table[c].values for c in ("Theta (radians)", "V_r", "V_theta"))

    def slope(theta):
        v_r, v_t = np.interp(theta, rays, V_r), np.interp(theta, rays, V_theta)
        return v_t * np.cos(theta) / (v_r * np.cos(theta) - v_t * np.sin(theta))

    x, y, z = (np.asarray(points, dtype=float) - vertex).T
    x_end = x_end - vertex[:, 0]
    radius = np.hypot(y, z)
    theta = np.arctan2(radius, x)
    h = np.log(x_end / x) / n_steps
    x_steps = x[:, None] * np.exp(h[:, None] * np.arange(n_steps + 1))
    x_steps[:, -1] = x_end
    thetas = [theta]
    for _ in range(n_steps):
        k1 = slope(theta)
        k2 = slope(theta + 0.5 * h * k1)
        k3 = slope(theta + 0.5 * h * k2)
        k4 = slope(theta + h * k3)
        theta = theta + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        thetas.append(theta)

    scale = x_steps * np.tan(np.column_stack(thetas)) / radius[:, None]
    return np.stack([x_steps, y[:, None] * scale, z[:, None] * scale], axis=-1) + vertex[:, None]


def trace_streamlines(flow_table, leading_edge, n_steps=50, vertex=(0.0, 0.0, 0.0)):
    """
    Traces the streamline from every leading-edge point to the base plane.

    Parameters
    ----------
    flow_table : pd.DataFrame
        Output of ConicalFlowAnalyzer.tabulate_tm_shock_to_cone().
    leading_edge : array of float
        (n, 3) points on the shock cone. The largest x is the base plane.
    n_steps : int
        Steps along each streamline.
    vertex : array of float
        As for follow_streamlines().

    Returns
    -------
    np.ndarray
        (n, n_steps + 1, 3) grid of points. A leading-edge point already on the
        base plane is repeated.
    """
    leading_edge = np.asarray(leading_edge, dtype=float)
    x, y, z = (leading_edge - vertex).T
    theta_s = flow_table["Theta (radians)"].iloc[-1]
    # The tolerance admits fitted curves; the velocity just behind the shock is
    # used for a point slightly outside it.
    off_shock = np.degrees(np.abs(np.arctan2(np.hypot(y, z), x) - theta_s).max())
    if off_shock > 0.1:
        raise ValueError(f"the leading edge strays {off_shock:.3f} deg from the "
                         f"{np.degrees(theta_s):.3f} deg shock cone")
    return follow_streamlines(flow_table, leading_edge, leading_edge[:, 0].max(), n_steps, vertex)


def _triangulate(sheets, both_sides):
    """Triangles of (grid, axis, sign) sheets, whose outward normals have that sign along that axis."""
    size = np.ptp(sheets[0][0][..., 0])
    triangles = []
    for grid, axis, sign in sheets:
        a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]
        tri = np.concatenate([np.stack(t, axis=2).reshape(-1, 3, 3) for t in ((a, b, c), (a, c, d))])
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        flip = normals[:, axis] * sign < 0
        tri[flip] = tri[flip][:, ::-1]
        # The wingtip streamline of a sharp surface is a single point, and a
        # leading edge may repeat a point, so some cells collapse.
        triangles.append(tri[np.linalg.norm(normals, axis=1) > 1e-12 * size**2])
    tri = np.concatenate(triangles)
    return np.concatenate([tri, (tri * [1, 1, -1])[:, ::-1]]) if both_sides else tri


def _write_stl(path, tri):
    stl = mesh.Mesh(np.zeros(len(tri), dtype=mesh.Mesh.dtype))
    stl.vectors[:] = tri
    stl.save(str(path))


@dataclass
class UpperSurface:
    """
    An upper surface shaped by an expansion, from hypyrider.upper_surface.

    grid[i, j] is point j along the streamline from point i of
    LowerSurface.upper_edge. M is the Mach number there, and spacing is the
    distance between neighbouring streamlines, to any scale.
    """
    grid: np.ndarray
    M: np.ndarray
    spacing: np.ndarray

    def triangles(self, both_sides=False):
        """(n, 3, 3) array of triangles with outward (+y) normals; empty ones are left out."""
        return _triangulate([(self.grid, 1, 1)], both_sides)

    def write_stl(self, path, both_sides=False):
        """Writes a binary STL, which stores no length unit and only single precision."""
        _write_stl(path, self.triangles(both_sides))


@dataclass
class LowerSurface:
    """
    grid[i, j] is point j along the streamline from leading-edge point i. With
    a blunt leading edge, edge[i, k] is point k around the edge, from the lower
    surface to the upper surface. A sharp surface has no edge. Without an upper
    surface, the vehicle has a freestream-aligned one.

    The flow is that of one cone with its vertex at the origin, or, with
    vertex, that of a different cone for every streamline; see
    hypyrider.osculating_cones.
    """
    grid: np.ndarray
    flow_table: pd.DataFrame  # Taylor-Maccoll solution from cone to shock
    edge: np.ndarray | None = None
    edge_radius: np.ndarray | None = None  # one value per row of edge
    upper: UpperSurface | None = None
    vertex: np.ndarray | None = None  # (n, 3), the cone of each row of grid

    def from_vertex(self, centres):
        """
        Directions in which the cone sees the cells of grid, as (..., 3)
        vectors of any length. The flow depends on nothing else.

        With one cone these are the given cell centres. With many, a cell lies
        between two cones and gets the mean direction of its corners.
        """
        if self.vertex is None:
            return centres
        seen = self.grid - self.vertex[:, None]
        seen = seen / np.linalg.norm(seen, axis=-1, keepdims=True)
        return 0.25 * (seen[:-1, :-1] + seen[:-1, 1:] + seen[1:, :-1] + seen[1:, 1:])

    @property
    def axis_distance(self):
        """Distance of every grid point from the axis of its cone."""
        seen = self.grid if self.vertex is None else self.grid - self.vertex[:, None]
        return np.hypot(seen[..., 1], seen[..., 2])

    @property
    def upper_edge(self):
        """Where the upper surface starts."""
        return self.grid[:, 0] if self.edge is None else self.edge[:, -1]

    def triangles(self, both_sides=False):
        """
        (n, 3, 3) array of triangles with outward normals: the lower surface,
        then the blunt edge if there is one. Empty triangles are left out.
        """
        return _triangulate([(self.grid, 1, -1)] + ([] if self.edge is None else [(self.edge, 0, -1)]), both_sides)

    def write_stl(self, path, both_sides=False):
        """Writes a binary STL, which stores no length unit and only single precision."""
        _write_stl(path, self.triangles(both_sides))

    def write_streamlines(self, path):
        """
        Writes a Pointwise segment file: the streamlines, then two-point
        segments joining neighbours along the leading edge and the base.
        """
        lines = [line for line in self.grid if np.ptp(line[:, 0]) > 0]
        ends = [np.stack(pair) for j in (0, -1) for pair in zip(self.grid[:-1, j], self.grid[1:, j])]
        with open(path, "w") as f:
            for segment in lines + ends:
                f.write(f"{len(segment)}\n")
                f.writelines(f"{x}\t{y}\t{z}\n" for x, y, z in segment)


def build_lower_surface(M1, gamma, theta_s, leading_edge, n_steps=50):
    """
    Traces the lower surface of a cone-derived waverider at its design point.

    Parameters
    ----------
    M1 : float
        Design Mach number.
    gamma : float
        Specific heat ratio.
    theta_s : float
        Shock angle in radians.
    leading_edge : array of float
        (n, 3) points on the shock cone, from the centreline to the wingtip,
        e.g. from leading_edge_from_planform(). The largest x is the base plane.
    n_steps : int
        Cells along each streamline.

    Returns
    -------
    LowerSurface
    """
    flow_table = ConicalFlowAnalyzer(M1, gamma).tabulate_tm_shock_to_cone(theta_s)
    return LowerSurface(trace_streamlines(flow_table, leading_edge, n_steps), flow_table)
