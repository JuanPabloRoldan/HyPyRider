"""
Upper surfaces: freestream-aligned, or shaped so that the flow over it expands.

    lower = build_lower_surface(M1=8, gamma=1.4, theta_s=theta_s, leading_edge=points)
    upper = build_expansion_surface(lower, M=8, gamma=1.4, drop=0.3)
    performance = analyze(lower, condition, upper)

The expansion surface is made of streamlines of the flow over a round afterbody:
a cylinder along the freestream that starts to shrink as a parabola,

    r = radius - drop (x / length)^2,    x from the start of the expansion.

Its axis lies below the vehicle. The flow is undisturbed ahead of the Mach cone
from the start of the parabola, so the leading edge must stay ahead of that cone
everywhere. Then the upper surface leaves the lower-surface design unchanged.
"""
import warnings
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from hypyrider.mach_cone_vertex import mach_cone_vertex
from hypyrider.moc_solver import AxisymMoC
from hypyrider.point import Point
from hypyrider.waverider_geometry import StreamSurface


class ExpansionFlow:
    """
    Flow over a parabolic afterbody, by the method of characteristics.

    x, r, theta, M and psi are arrays over a characteristic mesh. Row i is the
    right-running characteristic from point i of the first Mach line; column j
    is left-running. Points that are not needed to cover x <= length are NaN.
    psi is the stream function, r^2 / 2 in the freestream.
    """

    def __init__(self, M, gamma, radius, drop, length, n=40):
        """
        Parameters
        ----------
        M, gamma : float
            Freestream Mach number and specific heat ratio.
        radius : float
            Radius of the cylinder ahead of the expansion.
        drop : float
            Decrease of the radius at x = length, between 0 and radius.
        length : float
            Length of the expansion. The flow is covered up to here.
        n : int
            Mesh points along the first Mach line. The error falls as 1/n^2.

        Raises
        ------
        ValueError
            If the wall is not valid, or turns faster than the flow can follow.
        """
        if not (0 < drop < radius and length > 0):
            raise ValueError("the drop must lie between zero and the radius, over a positive length")
        self.M_inf, self.gamma = M, gamma
        self.radius, self.drop, self.length = radius, drop, length
        self.tan_mu = 1 / np.sqrt(M**2 - 1)

        q = 1 / np.sqrt(1 + 2 / ((gamma - 1) * M**2))  # over the limiting speed
        solver = AxisymMoC(1.0, gamma, {"x1": 0.0, "r1": radius, "x2": length, "r2": radius - drop})
        # Past the end the wall runs straight on, since the parabola would curve
        # away from the last characteristic. This parabola is nearly a line.
        far, slope = 1e3 * length, -2 * drop / length
        beyond = AxisymMoC(1.0, gamma, {"x1": length - far, "r1": radius - drop - 0.5 * slope * far,
                                        "x2": length, "r2": radius - drop})
        fields = np.full((5, n + 1, n + 1), np.nan)  # x, r, theta, M, q

        def at(i, j):
            return Point(*fields[:, i, j])

        def store(i, j, point):
            fields[:, i, j] = point.x, point.r, point.theta, point.M, point.q

        x = np.linspace(0, length, n + 1)
        fields[:, :, 0] = np.stack(np.broadcast_arrays(x, radius + x * self.tan_mu, 0.0, M, q))
        last = n  # column of the first wall point at or beyond the end
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")  # a failure at the wall raises below instead
            # Points with equal i + j do not depend on each other
            for total in range(2, 2 * n + 1):
                j = np.arange(max(1, total - n), min((total - 1) // 2, last) + 1)
                if len(j):
                    i = total - j
                    store(i, j, solver.solve_internal_point(at(i - 1, j), at(i, j - 1), 30, 1e-10))
                wall = total // 2
                if total % 2 == 0 and wall <= last:
                    point = solver.solve_wall_point(at(wall, wall - 1), 30, 1e-10)
                    if point is None or not point.x < length:
                        point = beyond.solve_wall_point(at(wall, wall - 1), 30, 1e-10)
                        if point is not None and point.x < length * (1 - 1e-6):
                            point = None
                    if point is None or not point.M > 1:
                        raise ValueError("the upper surface turns faster than the flow can follow; reduce the drop")
                    store(wall, wall, point)
                    if point.x >= length:
                        last = wall
        self.x, self.r, self.theta, self.M, _ = fields
        self.last_wall = last

        # Mass flow from the Mach line inward along each right-running characteristic
        flux = ((1 + 0.5 * (gamma - 1) * M**2) / (1 + 0.5 * (gamma - 1) * self.M**2))**(1 / (gamma - 1)) * fields[4] / q
        axial, radial = flux * np.cos(self.theta), flux * self.r * np.sin(self.theta)
        steps = (0.25 * (axial[:, 1:] + axial[:, :-1]) * np.diff(self.r**2, axis=1)
                 - 0.5 * (radial[:, 1:] + radial[:, :-1]) * np.diff(self.x, axis=1))
        start = 0.5 * self.r[:, :1]**2
        self.psi = np.hstack([start, start + np.cumsum(steps, axis=1)])
        k = np.arange(last + 1)
        self.mass_error = np.abs(self.psi[k, k] / (0.5 * radius**2) - 1).max()
        self.psi[k, k] = 0.5 * radius**2  # the wall is a streamline

        # Characteristics of one family cross where a shock would form. That can
        # happen beyond the end, where it does not matter.
        ahead = np.fmax.accumulate(self.x, axis=1)[:, :-1] < length
        crossed = np.isfinite(self.x[:, 1:]) & ~((np.diff(self.x, axis=1) > 0) & (np.diff(self.psi, axis=1) < 0))
        if np.any(crossed & ahead):
            raise ValueError("the expansion ends in a shock before the base; reduce the drop")
        self.points = np.sum(np.isfinite(self.x), axis=1)  # to use on each row
        rows = np.any(crossed, axis=1)
        self.points[rows] = np.argmax(crossed[rows], axis=1) + 1

    def streamlines(self, start_radius, x):
        """
        Follows streamlines from the undisturbed flow.

        Parameters
        ----------
        start_radius : array of float
            (n,) radii in the undisturbed flow, at least the cylinder radius.
        x : array of float
            (n, m) stations at which to give each streamline, at most length.

        Returns
        -------
        tuple of np.ndarray
            (n, m) radius and Mach number.

        Raises
        ------
        ValueError
            If the mesh does not reach a station.
        """
        start_radius = np.asarray(start_radius, dtype=float)
        psi = np.maximum(0.5 * start_radius**2, 0.5 * self.radius**2)
        onset = (start_radius - self.radius) / self.tan_mu

        # Where each streamline crosses each characteristic: x, r^2, slope, M.
        # The last crossing is with the left-running one from the end of the wall,
        # which close to the wall is the only one that lies beyond the end.
        nodes = np.full((4, len(psi), len(self.x) + 1), np.nan)
        lines = [(i, slice(self.points[i] - 1, None, -1)) for i in range(1, len(self.x))]
        whole = self.points[self.last_wall:] > self.last_wall
        lines.append((self.last_wall + np.arange(len(whole) if whole.all() else np.argmin(whole)), self.last_wall))
        for column, line in enumerate(lines, start=1):
            known = self.psi[line]
            if not len(known):
                continue
            inside = (psi >= known[0]) & (psi <= known[-1])
            for node, value in zip(nodes, (self.x, self.r**2, np.tan(self.theta), self.M)):
                node[inside, column] = np.interp(psi[inside], known, value[line])
        nodes[1] = np.sqrt(nodes[1])

        r, M = np.empty(x.shape), np.empty(x.shape)
        for k, station in enumerate(x):
            before = np.fmax.accumulate(np.append(onset[k], nodes[0, k, :-1]))
            keep = nodes[0, k] > before + 1e-9 * self.length
            path = np.column_stack([[onset[k], start_radius[k], 0.0, self.M_inf], nodes[:, k, keep]])
            M[k] = np.interp(station, path[0], path[3])
            if station.max() > max(path[0, -1], onset[k]) + 1e-9 * self.length:
                raise ValueError("the characteristic mesh does not reach the end of the surface; reduce the drop")
            if path.shape[1] == 1:
                r[k] = start_radius[k]
                continue
            # Cubic between crossings, from the radius and slope at both
            a = np.clip(np.searchsorted(path[0], station) - 1, 0, path.shape[1] - 2)
            h = path[0, a + 1] - path[0, a]
            t = np.maximum((station - path[0, a]) / h, 0)
            r[k] = (path[1, a] * (1 + 2 * t) * (1 - t)**2 + path[1, a + 1] * t**2 * (3 - 2 * t)
                    + h * t * (1 - t) * (path[2, a] * (1 - t) - path[2, a + 1] * t))
        return r, M


@dataclass
class UpperSurface(StreamSurface):
    """The upper surface, on the same leading edge and x stations as the lower one."""
    M: np.ndarray  # Mach number at the grid points
    outward_y: ClassVar[int] = 1

    def cell_mach(self):
        """Mach number at the centre of each cell."""
        return 0.25 * (self.M[:-1, :-1] + self.M[:-1, 1:] + self.M[1:, :-1] + self.M[1:, 1:])


def freestream_surface(lower, M):
    """Upper surface that runs straight back from the leading edge of a lower surface."""
    grid = lower.grid.copy()
    grid[..., 1:] = lower.grid[:, :1, 1:]
    return UpperSurface(grid, np.full(grid.shape[:2], float(M)))


def expansion_axis_depth(leading_edge, M):
    """
    Distance of the expansion axis below the nose that puts both the nose and
    the wingtip on the first Mach cone, as in mach_cone_vertex(). At most 10
    vehicle lengths, where the expansion is nearly planar.
    """
    leading_edge = np.asarray(leading_edge, dtype=float)
    length, rise, _ = leading_edge[-1] - leading_edge[0]
    if rise >= length / np.sqrt(M**2 - 1):  # the wingtip is ahead of the cone wherever the axis is
        return 10 * length
    return min(leading_edge[0, 1] - mach_cone_vertex(leading_edge, M)[1], 10 * length)


def build_expansion_surface(lower, M, gamma, drop, axis_depth=None, n_characteristics=40):
    """
    Upper surface shaped by an expansion that starts as far forward as it can.

    Parameters
    ----------
    lower : LowerSurface
        From build_lower_surface(), with its leading edge starting at z = 0.
    M, gamma : float
        Design Mach number and specific heat ratio, as for the lower surface.
    drop : float
        How far the wall of the generating flow has dropped at the base, as a
        fraction of the centreline base thickness under a freestream-aligned
        upper surface. The centreline follows that wall when the nose is the
        leading-edge point closest to the axis, and drops less otherwise.
        0 gives the freestream-aligned surface.
    axis_depth : float
        Distance of the expansion axis below the nose, in the unit of the
        surface. The default is expansion_axis_depth().
    n_characteristics : int
        Mesh points along the first Mach line of the expansion.

    Returns
    -------
    UpperSurface

    Raises
    ------
    ValueError
        If the flow cannot follow the surface, or it would cross the lower surface.
    """
    leading_edge = lower.grid[:, 0]
    if abs(leading_edge[0, 2]) > 1e-9 * lower.grid[-1, -1, 0]:
        raise ValueError("the leading edge must start on the centreline, z = 0")
    if drop == 0:
        return freestream_surface(lower, M)
    depth = expansion_axis_depth(leading_edge, M) if axis_depth is None else axis_depth
    if not depth > 0:
        raise ValueError("the leading edge is too narrow for an expansion at this Mach number")

    axis = leading_edge[0, 1] - depth
    height, z = leading_edge[:, 1] - axis, leading_edge[:, 2]
    radius = np.hypot(height, z)
    cylinder = radius.min()
    # Start where the Mach cone touches the leading edge, so that no point is behind it
    start = np.max(leading_edge[:, 0] - (radius - cylinder) * np.sqrt(M**2 - 1))
    thickness = leading_edge[0, 1] - lower.grid[0, -1, 1]
    flow = ExpansionFlow(M, gamma, cylinder, drop * thickness, lower.grid[0, -1, 0] - start, n_characteristics)

    x = lower.grid[..., 0]
    r, mach = flow.streamlines(radius, x - start)
    scale = r / radius[:, None]
    upper = UpperSurface(np.stack([x, axis + height[:, None] * scale, z[:, None] * scale], axis=-1), mach)
    if overlap(lower, upper) > 1e-4 * np.ptp(x):
        raise ValueError("the upper surface crosses the lower one; reduce the drop")
    return upper


def overlap(lower, upper, stations=(0.25, 0.5, 0.75, 1.0)):
    """
    Largest distance by which the upper surface lies below the lower one.

    Compares cross-sections at fractions of the length; 0 if they do not cross.
    """
    x = lower.grid[..., 0]
    worst = 0.0
    for cut in x[0, 0] + np.asarray(stations) * (x[0, -1] - x[0, 0]):
        rows = np.flatnonzero(x[:, 0] <= cut)
        sections = [np.array([[np.interp(cut, x[i], surface.grid[i, :, c]) for i in rows] for c in (1, 2)])
                    for surface in (lower, upper)]
        (y_low, z_low), (y_up, z_up) = sections
        worst = max(worst, np.max(np.interp(z_up, z_low, y_low) - y_up))
    return worst
