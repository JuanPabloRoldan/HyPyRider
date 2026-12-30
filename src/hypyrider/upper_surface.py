"""
Upper surfaces shaped so that the flow over them expands.

    lower = build_lower_surface(M1=8, gamma=1.4, theta_s=theta_s, leading_edge=points)
    vehicle = add_expansion_surface(lower, M=8, gamma=1.4, drop=0.3)
    performance = analyze(vehicle, condition)

The expansion surface is made of streamlines of the flow over a round afterbody:
a cylinder along the freestream that starts to shrink as a parabola,

    r = radius - drop (x / length)^2,    x from the start of the expansion.

Its axis lies below the vehicle. The flow is undisturbed ahead of the Mach cone
from the start of the parabola, so the leading edge must stay ahead of that cone
everywhere. Then the upper surface leaves the lower-surface design unchanged.
With a blunt leading edge, the surface starts where the cylinder ends.
"""
import warnings
from dataclasses import replace

import numpy as np

from hypyrider.aerodynamics import _cells, upper_grid
from hypyrider.mach_cone_vertex import mach_cone_vertex
from hypyrider.moc_solver import AxisymMoC
from hypyrider.off_design_flow import flat_upper_surface, wedge_curves
from hypyrider.point import Point
from hypyrider.waverider_geometry import UpperSurface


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


def add_expansion_surface(surface, M, gamma, drop, axis_depth=None, n_characteristics=40):
    """
    Gives a vehicle an upper surface shaped by an expansion that starts as far forward as it can.

    Parameters
    ----------
    surface : LowerSurface
        From build_lower_surface() or blunt_leading_edge(), starting at z = 0.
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
    LowerSurface
        The same vehicle with its upper surface in .upper.

    Raises
    ------
    ValueError
        If the flow cannot follow the surface, or it would cross the lower surface.
    """
    surface = replace(surface, upper=None)
    leading_edge = surface.upper_edge
    x_base = surface.grid[0, -1, 0]
    if abs(leading_edge[0, 2]) > 1e-9 * x_base:
        raise ValueError("the leading edge must start on the centreline, z = 0")
    if drop == 0:
        return surface
    depth = expansion_axis_depth(leading_edge, M) if axis_depth is None else axis_depth
    if not depth > 0:
        raise ValueError("the leading edge is too narrow for an expansion at this Mach number")

    axis = leading_edge[0, 1] - depth
    height, z = leading_edge[:, 1] - axis, leading_edge[:, 2]
    radius = np.hypot(height, z)
    cylinder = radius.min()
    # Start where the Mach cone touches the leading edge, so that no point is behind it
    start = np.max(leading_edge[:, 0] - (radius - cylinder) * np.sqrt(M**2 - 1))
    thickness = leading_edge[0, 1] - surface.grid[0, -1, 1]
    flow = ExpansionFlow(M, gamma, cylinder, drop * thickness, x_base - start, n_characteristics)

    x = upper_grid(surface)[..., 0]
    r, mach = flow.streamlines(radius, x - start)
    scale = r / radius[:, None]
    grid = np.stack([x, axis + height[:, None] * scale, z[:, None] * scale], axis=-1)
    # The streamlines stay in planes through the axis, so their spacing follows the radius
    vehicle = replace(surface, upper=UpperSurface(grid, mach, r))
    if overlap(vehicle) > 1e-4 * np.ptp(x):
        raise ValueError("the upper surface crosses the lower one; reduce the drop")
    return vehicle


def _prandtl_meyer(M, gamma):
    k, beta = np.sqrt((gamma + 1) / (gamma - 1)), np.sqrt(np.asarray(M)**2 - 1)
    return k * np.arctan(beta / k) - np.arctan(beta)


def _expand(M, turn, gamma):
    """Mach number after an expansion from M through an angle (radians). Both may be arrays."""
    target = _prandtl_meyer(M, gamma) + turn
    limit = _prandtl_meyer(1e3, gamma)
    if np.any(target >= limit):
        raise ValueError("the flow cannot follow the upper surface at this Mach number and incidence")
    beta = np.sqrt(np.broadcast_to(M, target.shape)**2 - 1)
    for _ in range(60):  # Newton in sqrt(M^2 - 1) rises steadily to the root, since the angle is concave in it
        mach2, k2 = 1 + beta**2, (gamma + 1) / (gamma - 1)
        step = (target - _prandtl_meyer(np.sqrt(mach2), gamma)) / (1 / (1 + beta**2 / k2) - 1 / mach2)
        beta = beta + step
        if np.all(np.abs(step) < 1e-11 * beta):
            break
    return np.sqrt(1 + beta**2)


def off_design_upper_conditions(surface, condition, alpha_deg=0.0):
    """
    Pressure (Pa), temperature (K) and Mach number in each cell of the upper surface, at any Mach number.

    An estimate for an expansion surface, exact at the design point. Each cell
    keeps the Prandtl-Meyer angle through which the flow has expanded there at
    the design point. Incidence first turns the freestream by the change in the
    angle between the cell and the wind, through an expansion or a shock. Both
    steps are exact for a planar expansion, apart from waves reflected from the
    shock. The flow around the vehicle from incidence is left out.

    Against the method of characteristics on the same wall, for a design at
    Mach 8 flown at Mach 4 to 12 without incidence, the force from the reduced
    pressure is 3% low to 11% high.

    Parameters
    ----------
    surface : LowerSurface
    condition : FlightCondition
    alpha_deg : float
        Angle of attack; positive turns the upper surface away from the wind.

    Raises
    ------
    ValueError
        If the flow would leave the surface, or a shock on it would detach.
    """
    M, gamma, shape = condition.M, condition.gamma, tuple(n - 1 for n in surface.grid.shape[:2])
    if surface.upper is None:
        top = flat_upper_surface(M, gamma, alpha_deg)
        return tuple(np.full(shape, value) for value in (
            condition.p * top["p_ratio"], condition.T * top["T_ratio"], top["Mach"]))

    nodes = surface.upper.M
    design = 0.25 * (nodes[:-1, :-1] + nodes[:-1, 1:] + nodes[1:, :-1] + nodes[1:, 1:])
    expanded = _prandtl_meyer(design, gamma) - _prandtl_meyer(nodes[0, 0], gamma)

    area, _, _ = _cells(surface.upper.grid)
    size = np.linalg.norm(area, axis=-1, keepdims=True)
    normal = np.divide(area, size, out=np.zeros_like(area), where=size > 1e-12 * size.max())
    normal = normal * np.sign(area[..., 1].sum())
    wind = np.array([np.cos(np.radians(alpha_deg)), np.sin(np.radians(alpha_deg)), 0])
    turn = np.arcsin(np.clip(normal @ wind, -1, 1)) - np.arcsin(np.clip(normal[..., 0], -1, 1))

    into, away = np.maximum(-turn, 0), np.maximum(turn, 0)
    T0, total = 1 + 0.5 * (gamma - 1) * M**2, 1.0  # total is the total pressure over that of the freestream
    mach = np.full(shape, float(M))
    if np.any(into > 0):
        Cp, entropy, largest = wedge_curves(M, gamma)
        if into.max() > largest:
            raise ValueError(f"at Mach {M:g} the shock on the upper surface detaches at {alpha_deg:g} deg")
        total = np.exp(-entropy(into))
        behind = ((1 + 0.5 * gamma * M**2 * Cp(into)) / total)**((gamma - 1) / gamma)
        mach = np.sqrt(2 / (gamma - 1) * (T0 / behind - 1))
    mach = _expand(mach, away + expanded, gamma)
    T_ratio = T0 / (1 + 0.5 * (gamma - 1) * mach**2)
    return condition.p * total * T_ratio**(gamma / (gamma - 1)), condition.T * T_ratio, mach


def overlap(surface, stations=(0.25, 0.5, 0.75, 1.0)):
    """
    Largest distance by which the upper surface lies below the lower one.

    Compares cross-sections at fractions of the length; 0 if they do not cross.
    """
    def section(grid, cut):
        rows = [line for line in grid if line[0, 0] <= cut]
        return np.array([[np.interp(cut, line[:, 0], line[:, c]) for line in rows] for c in (1, 2)])

    lower, upper = surface.grid, upper_grid(surface)
    first, last = lower[0, 0, 0], lower[0, -1, 0]
    worst = 0.0
    for cut in first + np.asarray(stations) * (last - first):
        (y_low, z_low), (y_up, z_up) = section(lower, cut), section(upper, cut)
        worst = max(worst, np.max(np.interp(z_up, z_low, y_low) - y_up))
    return worst
