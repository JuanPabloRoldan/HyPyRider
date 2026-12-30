"""
One path from design inputs to a lower-surface mesh.

    surface = build_lower_surface(M1=10, gamma=1.2, theta_s=np.radians(20), leading_edge=points)
    surface.write_stl("lower.stl")

Coordinates: x is the cone axis, pointing downstream, with the cone vertex at
the origin. The lower surface faces -y. Any length unit works, and the output is
in the unit of the leading-edge points.
"""
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd
from stl import mesh

from hypyrider.conical_flow_analyzer import ConicalFlowAnalyzer


def trace_streamlines(flow_table, leading_edge, n_steps=50):
    """
    Traces the streamline from every leading-edge point to the base plane.

    In conical flow the velocity depends only on the ray angle theta from the
    cone vertex, so with r = x / cos(theta) a streamline obeys

        d(theta)/d(ln x) = V_theta cos(theta) / (V_r cos(theta) - V_theta sin(theta))

    RK4 in ln(x) runs from the leading edge to the base exactly. The flow has no
    swirl, so each streamline stays in its meridional plane.

    Parameters
    ----------
    flow_table : pd.DataFrame
        Output of ConicalFlowAnalyzer.tabulate_tm_shock_to_cone().
    leading_edge : array of float
        (n, 3) points on the shock cone. The largest x is the base plane.
    n_steps : int
        Steps along each streamline.

    Returns
    -------
    np.ndarray
        (n, n_steps + 1, 3) grid of points. A leading-edge point already on the
        base plane is repeated.
    """
    rays, V_r, V_theta = (flow_table[c].values for c in ("Theta (radians)", "V_r", "V_theta"))

    def slope(theta):
        v_r, v_t = np.interp(theta, rays, V_r), np.interp(theta, rays, V_theta)
        return v_t * np.cos(theta) / (v_r * np.cos(theta) - v_t * np.sin(theta))

    x, y, z = np.asarray(leading_edge, dtype=float).T
    radius = np.hypot(y, z)
    theta = np.arctan2(radius, x)
    # The tolerance admits fitted curves; the velocity just behind the shock is
    # used for a point slightly outside it.
    off_shock = np.degrees(np.abs(theta - rays[-1]).max())
    if off_shock > 0.1:
        raise ValueError(f"the leading edge strays {off_shock:.3f} deg from the "
                         f"{np.degrees(rays[-1]):.3f} deg shock cone")

    h = np.log(x.max() / x) / n_steps
    x_steps = x[:, None] * np.exp(h[:, None] * np.arange(n_steps + 1))
    x_steps[:, -1] = x.max()
    thetas = [theta]
    for _ in range(n_steps):
        k1 = slope(theta)
        k2 = slope(theta + 0.5 * h * k1)
        k3 = slope(theta + 0.5 * h * k2)
        k4 = slope(theta + h * k3)
        theta = theta + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        thetas.append(theta)

    scale = x_steps * np.tan(np.column_stack(thetas)) / radius[:, None]
    return np.stack([x_steps, y[:, None] * scale, z[:, None] * scale], axis=-1)


@dataclass
class StreamSurface:
    """grid[i, j] is point j along the streamline from leading-edge point i."""
    grid: np.ndarray
    outward_y: ClassVar[int] = -1  # sign of y on the outward normals

    def triangles(self, both_sides=False):
        """(n, 3, 3) array of triangles with outward normals; empty ones are left out."""
        a, b = self.grid[:-1, :-1], self.grid[:-1, 1:]
        d, c = self.grid[1:, :-1], self.grid[1:, 1:]
        tri = np.concatenate([np.stack(t, axis=2).reshape(-1, 3, 3) for t in ((a, b, c), (a, c, d))])

        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        flip = normals[:, 1] * self.outward_y < 0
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


@dataclass
class LowerSurface(StreamSurface):
    flow_table: pd.DataFrame  # Taylor-Maccoll solution from cone to shock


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
