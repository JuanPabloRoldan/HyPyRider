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

from streamline_integrator import StreamlineIntegrator


def leading_edge_from_planform(y, z, theta_s):
    """
    Leading edge whose view along the freestream is the curve (y, z).

    Every such curve gives a valid waverider: each point is carried along x to
    where it meets the shock cone, x = sqrt(y^2 + z^2) / tan(theta_s).

    Parameters
    ----------
    y, z : array of float
        Curve in the plane normal to the freestream, from the centreline
        (z = 0) to the wingtip, with y < 0. The wingtip is on the base plane,
        so it must be the point farthest from the cone axis.
    theta_s : float
        Shock angle in radians.

    Returns
    -------
    np.ndarray
        (n, 3) array of x, y, z.
    """
    y, z = np.asarray(y, dtype=float), np.asarray(z, dtype=float)
    return np.column_stack([np.hypot(y, z) / np.tan(theta_s), y, z])


@dataclass
class LowerSurface:
    """grid[i, j] is point j along the streamline from leading-edge point i."""
    grid: np.ndarray
    flow_table: pd.DataFrame  # Taylor-Maccoll solution from cone to shock

    def triangles(self, both_sides=False):
        """(n, 3, 3) array of triangles with outward (-y) normals; empty ones are left out."""
        a, b = self.grid[:-1, :-1], self.grid[:-1, 1:]
        d, c = self.grid[1:, :-1], self.grid[1:, 1:]
        tri = np.concatenate([np.stack(t, axis=2).reshape(-1, 3, 3) for t in ((a, b, c), (a, c, d))])

        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        flip = normals[:, 1] > 0
        tri[flip] = tri[flip][:, ::-1]

        # The wingtip streamline is a single point, and a leading edge may
        # repeat a point, so some cells collapse.
        size = np.ptp(self.grid[..., 0])
        tri = tri[np.linalg.norm(normals, axis=1) > 1e-12 * size**2]

        if both_sides:
            tri = np.concatenate([tri, (tri * [1, 1, -1])[:, ::-1]])
        return tri

    def write_stl(self, path, both_sides=False):
        """Writes a binary STL, which stores no length unit and only single precision."""
        tri = self.triangles(both_sides)
        stl = mesh.Mesh(np.zeros(len(tri), dtype=mesh.Mesh.dtype))
        stl.vectors[:] = tri
        stl.save(str(path))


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
    leading_edge = np.asarray(leading_edge, dtype=float)
    integrator = StreamlineIntegrator(gamma, M1, theta_s, n_steps)
    integrator.LE_points = pd.DataFrame(leading_edge, columns=["X", "Y", "Z"])
    integrator.create_lower_surface()

    points = np.array(integrator.streamline_data)
    grid = np.empty((len(leading_edge), n_steps + 1, 3))
    for i in range(len(leading_edge)):
        # A leading-edge point on the base plane gives one point, repeated here
        grid[i] = points[points[:, 3] == i, :3]
    return LowerSurface(grid, integrator.TM_tabulation)
