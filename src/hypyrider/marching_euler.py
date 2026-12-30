"""
Inviscid flow around a whole vehicle with rounded leading edges, one cross section after another.

HyPyRider's own flow fields stop at the leading edge, as if the shock sealed
it. This solver makes no such assumption. Along a slender vehicle the flow
stays supersonic in the x direction, so the steady Euler equations can be
marched downstream like an unsteady flow in the cross section, with x in place
of time. One run is a three-dimensional solution at the cost of a plane one,
whether the shock is attached, stands off a rounded edge or is fully detached.

Second-order finite volumes with an HLLE flux built on the steady wave slopes.
The gas is perfect and has the same total enthalpy everywhere, which replaces
the energy equation. There is no boundary layer.

Where the flow behind the shock is subsonic along x, marching has no solution.
That happens on a blunt edge with little sweep, so runs start a little behind
the nose. The lowest axial Mach number met is part of the result.
"""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

_B = np.concatenate([np.linspace(0.01, 1, 30)[:-1], np.linspace(1, 16, 600)])
_SLOPE = np.sinh(_B) / _B
# Over the freestream. Without friction the flow around the top of an edge can reach nearly a vacuum
_LOWEST_PRESSURE = 0.01


def _stretch(xi, first):
    """Maps [-1, 1] onto itself with slope `first` (0 to 1) in the middle and larger steps outside."""
    b = np.interp(1 / np.minimum(first, 0.999), _SLOPE, _B)
    return np.sinh(b * xi) / np.sinh(b)


class DeltaWing:
    """
    Flat-topped delta wing with a constant leading-edge radius and its apex at x = 0.

    The upper surface lies along x. The lower surface falls away from it by
    the angle `wedge`, measured normal to the edge. The edge is a cylinder
    that touches both. Angles in radians.
    """

    def __init__(self, sweep, wedge, radius):
        self.sweep, self.wedge, self.radius = sweep, wedge, radius

    def section(self, x):
        """
        Half-span, nose radius of the section, and a function of t that gives
        camber line and half-thickness at z = half-span * (1 - t^2).
        """
        sin, R = np.sin(self.sweep), self.radius
        sharp = x / np.tan(self.sweep)
        centre = R / np.tan(0.5 * self.wedge)
        tip = sharp - (centre - R) / sin

        def shape(t):
            n = (sharp - tip * (1 - t**2)) * sin  # distance from the sharp edge, normal to it
            arc = np.sqrt(np.maximum(R**2 - (n - centre)**2, 0))
            upper = np.where(n < centre, arc - R, 0)
            lower = np.where(n < centre - R * np.sin(self.wedge), -R - arc, -n * np.tan(self.wedge))
            return 0.5 * (upper + lower), 0.5 * (upper - lower)
        return tip, R * sin, shape


class Body:
    """
    A waverider from blunt_leading_edge(), with its freestream-aligned upper surface.

    It needs at least 60 or so points along the edge and 32 cells around it
    to be smooth enough.
    """

    def __init__(self, surface, x_start, n_stations=200):
        if surface.edge is None or surface.upper is not None:
            raise ValueError("the marched body needs a blunt leading edge and a freestream-aligned upper surface")
        # Further aft, the flat wingtip cuts into the round edge
        self.x_end = x_end = surface.edge[-1, :, 0].min()
        # Closer together where the planform turns quickly
        stations = x_start + (x_end - x_start) * np.linspace(0, 1, n_stations)**1.5
        t = np.linspace(0, 1, 201)**1.5
        around = []
        for line in np.moveaxis(surface.edge, 1, 0):
            further = np.append(True, line[1:, 0] > np.maximum.accumulate(line[:, 0])[:-1])
            around.append(PchipInterpolator(line[further, 0], line[further, 1:]))
        rows = [self._cut(surface, around, x, t) for x in stations]
        tip, camber, half = (np.array(column) for column in zip(*rows))
        self._tip, self._nose = CubicSpline(stations, tip), float(np.median(surface.edge_radius))
        self._t, self._shape = t, CubicSpline(stations, np.stack([camber, half], axis=1))

    @staticmethod
    def _cut(surface, around, x, t):
        lower, edge = surface.grid, surface.edge
        ring = np.array([curve(x) for curve in around])
        ahead = [i for i in range(len(edge)) if edge[i, 0, 0] < x]
        below = np.array([[np.interp(x, lower[i, :, 0], lower[i, :, axis]) for axis in (1, 2)] for i in ahead])
        above = np.array([edge[i, -1, 1:] for i in range(len(edge)) if edge[i, -1, 0] < x])
        line = np.concatenate([below, ring, above[::-1]])
        top = int(np.argmax(line[:, 1]))
        tip = line[top, 1]
        at = np.sqrt(np.maximum(1 - line[:, 1] / tip, 0))
        y_low = np.interp(t, at[top::-1], line[top::-1, 0])
        y_up = np.interp(t, at[top:], line[top:, 0])
        return tip, 0.5 * (y_up + y_low), 0.5 * (y_up - y_low)

    def section(self, x):
        camber, half = self._shape(x)
        return float(self._tip(x)), self._nose, lambda t: (np.interp(t, self._t, camber), np.interp(t, self._t, half))


class _Grid:
    """
    Grid of one cross section, from elliptic coordinates (mu, theta) whose
    focus lies half a nose radius inside the tip. theta runs from -90 deg on
    the lower centreline over 0 at the tip to 90 deg on the upper one. The
    camber line of the body is added as a vertical shear.
    """

    def __init__(self, body, depth, n_out, n_around, tip_cells, wall=None):
        self.body, self.depth = body, depth
        self.xi = np.linspace(-1, 1, n_around + 1)
        self.zeta = np.linspace(0, 1, n_out + 1)[:, None]
        self.tip_cells, self.wall = tip_cells, wall  # wall: height of the first cells, for viscous solvers

    def nodes(self, x):
        """(n_out + 1, n_around + 1) arrays of y and z."""
        tip, nose, shape = self.body.section(x)
        focus = tip - 0.5 * nose
        mu_nose = np.arccosh(tip / focus)
        first = 2 * mu_nose / self.tip_cells / (0.5 * np.pi) / (self.xi[1] - self.xi[0])
        theta = 0.5 * np.pi * _stretch(self.xi, first)
        theta[[0, -1]] = -0.5 * np.pi, 0.5 * np.pi
        cos, sin = np.cos(theta), np.abs(np.sin(theta))
        cos[[0, -1]] = 0

        # Where each line of constant theta leaves the body (bisection)
        low, high = np.zeros_like(theta), np.full_like(theta, np.arcsinh(3 * tip / focus))
        for _ in range(36):
            mu = 0.5 * (low + high)
            z = focus * np.cosh(mu) * cos
            half = shape(np.sqrt(np.maximum(1 - z / tip, 0)))[1]
            inside = (z < tip) & (focus * np.sinh(mu) * sin < half)
            low, high = np.where(inside, mu, low), np.where(inside, high, mu)
        body = 0.5 * (low + high)
        outer = np.arcsinh(self.depth(x) / focus)
        first = 2 * mu_nose / self.tip_cells
        if self.wall:
            first = self.wall / (focus * np.sqrt(np.sinh(body)**2 + sin**2))
        first = first * (len(self.zeta) - 1) / (outer - body)
        mu = body + (outer - body) * _stretch(self.zeta, first)
        z = focus * np.cosh(mu) * cos
        camber = shape(np.sqrt(np.maximum(1 - z / tip, 0)))[0]
        return camber + np.sign(theta) * focus * np.sinh(mu) * sin, z


@dataclass
class MarchResult:
    """
    x : (n,) stations where the flow was saved.
    y, z : (n, n_around + 1) body points, from the lower to the upper centreline.
    p : (n, n_around) wall pressure over freestream pressure in the cells between them.
    force : (n, 3) pressure force on half of the vehicle ahead of x, in units of freestream pressure times area.
    lower_force : (n, 3) the part of it on cells that face down.
    moment : (n,) nose-up moment of that force about the origin of x and y.
    lowest_axial_mach : float
    field : y, z (nodes) and p, u, v, w (cells) of the last section.
    """
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    p: np.ndarray
    force: np.ndarray
    lower_force: np.ndarray
    moment: np.ndarray
    lowest_axial_mach: float
    field: dict


def _steady_state(m, H, gamma):
    """Pressure and velocity from the fluxes of mass and momentum through a plane of constant x."""
    v, w = m[2] / m[0], m[3] / m[0]
    # (gamma + 1) / 2 u^2 - gamma (m1 / m0) u + (gamma - 1) (H - (v^2 + w^2) / 2) = 0, supersonic root
    b = gamma * m[1] / m[0]
    c = (gamma - 1) * (H - 0.5 * (v**2 + w**2))
    root = b**2 - 2 * (gamma + 1) * c
    u = (b + np.sqrt(np.maximum(root, 0))) / (gamma + 1)
    W = np.array([np.maximum(m[1] - m[0] * u, _LOWEST_PRESSURE), u, v, w])
    # Next to a vacuum the velocity can reach its limit; stop short of it
    q2, most = u**2 + v**2 + w**2, 2 * (H - 0.05 * gamma / (gamma - 1))
    W[1:] *= np.sqrt(np.minimum(1, most / q2))
    return W


def _sound_squared(W, H, gamma):
    return np.maximum((gamma - 1) * (H - 0.5 * (W[1]**2 + W[2]**2 + W[3]**2)), 0.05 * gamma)


def _axial_flux(W, rho):
    mass = rho * W[1]
    return np.array([mass, mass * W[1] + W[0], mass * W[2], mass * W[3]])


def _hlle(left, right, S, H, gamma):
    """Flux through faces with area vectors S (x, y, z), which point from left to right."""
    size = np.hypot(S[1], S[2]) + 1e-300
    ny, nz, slide = S[1] / size, S[2] / size, -S[0] / size

    def side(W):
        a2 = _sound_squared(W, H, gamma)
        rho, u, q = gamma * W[0] / a2, W[1], W[2] * ny + W[3] * nz
        axial = _axial_flux(W, rho)
        flux = np.array([rho * q, rho * q * u, rho * q * W[2] + W[0] * ny, rho * q * W[3] + W[0] * nz])
        # Slopes dn/dx of the Mach lines
        gap = np.maximum(u**2 - a2, 0.02 * a2)
        spread = np.sqrt(a2 * np.maximum(gap + q**2, 0))
        return axial, flux - slide * axial, (u * q - spread) / gap - slide, (u * q + spread) / gap - slide

    FL, GL, minL, maxL = side(left)
    FR, GR, minR, maxR = side(right)
    slow, fast = np.minimum(np.minimum(minL, minR), 0), np.maximum(np.maximum(maxL, maxR), 0)
    return size * (fast * GL - slow * GR + slow * fast * (FR - FL)) / (fast - slow + 1e-300)


def _faces(W):
    """Limited states on both sides of the faces along the last axis; W has two ghost cells at each end."""
    step = np.diff(W, axis=-1)
    before, after = step[..., :-1], step[..., 1:]
    product = before * after
    slope = np.where(product > 0, product / np.where(product > 0, before + after, 1), 0)  # half of van Leer's slope
    return W[..., 1:-2] + slope[..., :-1], W[..., 2:-1] - slope[..., 1:]


def _side_areas(old, new, dx, along_out):
    """Area vectors (x, y, z) of the faces swept between two sections by the grid lines in one direction."""
    if along_out:  # faces on lines of constant theta, pointing to larger theta
        a, b, c, d = old[:, :-1], old[:, 1:], new[:, :-1], new[:, 1:]
    else:  # faces on lines of constant mu, pointing outward
        a, b, c, d = old[:, :, 1:], old[:, :, :-1], new[:, :, 1:], new[:, :, :-1]
    (y1, z1), (y2, z2) = d - a, c - b
    return 0.5 * np.array([y1 * z2 - z1 * y2, (z1 - z2) * dx, (y2 - y1) * dx])


def march(body, M, x_start, x_end, alpha=0.0, gamma=1.4, depth=None, n_out=60, n_around=120, tip_cells=10,
          cfl=0.7, n_save=50, lowest_pressure=0.3):
    """
    Marches the flow around a body from x_start to x_end.

    Parameters
    ----------
    body : DeltaWing or Body
        Anything with their section() method. Symmetric about z = 0.
    M, alpha : float
        Freestream Mach number, and angle of attack in radians (positive raises
        the pressure on the lower surface).
    depth : function
        Of x: how far the grid reaches below and above the wing. It must hold
        the shock. The default is 1.6 Mach-cone radii from x = 0.
    n_out, n_around, tip_cells : int
        Cells away from the body, around half of it, and over the round tip.
    lowest_pressure : float
        Over freestream pressure, for the forces only. Without friction the
        flow around the top of the edge gets close to a vacuum, which a real
        one does not. The default is the estimate FlightCondition gives for a
        turbulent base. Use 0 for the plain result.

    Returns
    -------
    MarchResult

    Raises
    ------
    ValueError
        If the shock leaves the grid.
    """
    depth = depth or (lambda x: 1.6 * x / np.sqrt(M**2 - 1))
    grid = _Grid(body, depth, n_out, n_around, tip_cells)
    speed = M * np.sqrt(gamma)  # units: freestream density and pressure are 1
    H = gamma / (gamma - 1) + 0.5 * speed**2
    free = np.array([1.0, speed * np.cos(alpha), speed * np.sin(alpha), 0])[:, None, None]
    W = np.broadcast_to(free, (4, n_out, n_around)).copy()
    mirror = np.array([1, 1, 1, -1.0])[:, None, None]
    x = x_start
    old = np.array(grid.nodes(x))
    saves, next_save = [], x_start + (x_end - x_start) / n_save
    force, lower, moment, lowest = np.zeros(3), np.zeros(3), 0.0, np.inf

    def cell_area(nodes):
        (y1, z1), (y2, z2) = nodes[:, 1:, 1:] - nodes[:, :-1, :-1], nodes[:, 1:, :-1] - nodes[:, :-1, 1:]
        return 0.5 * np.abs(y1 * z2 - z1 * y2)

    def fluxes(W, Si, Sj):
        out = np.concatenate([W[:, :1], W[:, :1], W, np.broadcast_to(free, (4, 2, n_around))], axis=1)
        L, R = _faces(np.moveaxis(out, 1, -1))
        Fi = _hlle(np.moveaxis(L, -1, 1), np.moveaxis(R, -1, 1), Si, H, gamma)
        wall = np.maximum(1.5 * W[0, 0] - 0.5 * W[0, 1], 0.2 * W[0, 0])
        Fi[:, 0] = np.array([0 * wall, wall * Si[0, 0], wall * Si[1, 0], wall * Si[2, 0]])
        around = np.concatenate([mirror * W[:, :, 1:2], mirror * W[:, :, :1], W,
                                 mirror * W[:, :, -1:], mirror * W[:, :, -2:-1]], axis=2)
        Fj = _hlle(*_faces(around), Sj, H, gamma)
        return np.diff(Fi, axis=1) + np.diff(Fj, axis=2), wall

    area, dx = cell_area(old), None
    m = _axial_flux(W, gamma * W[0] / _sound_squared(W, H, gamma)) * area
    slide_i = slide_j = 0.0
    while True:
        # Step length from the Mach lines in each cell
        a2 = _sound_squared(W, H, gamma)
        gap = np.maximum(W[1]**2 - a2, 0.02 * a2)
        edge_i, edge_j = old[:, :, 1:] - old[:, :, :-1], old[:, 1:] - old[:, :-1]
        rate = 0
        for edge, slide, mean in ((edge_i, slide_i, lambda e: 0.5 * (e[:, 1:] + e[:, :-1])),
                                  (edge_j, slide_j, lambda e: 0.5 * (e[:, :, 1:] + e[:, :, :-1]))):
            dy, dz = mean(edge)
            length = np.hypot(dy, dz)
            q = (W[2] * dz - W[3] * dy) / np.maximum(length, 1e-300)
            steepest = (np.abs(W[1] * q) + np.sqrt(a2 * (gap + q**2))) / gap
            rate = rate + length * steepest + slide
        step = cfl * (area / rate).min()
        if not step > 0:
            raise FloatingPointError(f"the march broke down at x = {x:g}")
        dx = step if dx is None else min(step, 1.1 * dx)
        dx = min(dx, x_end - x) if x_end - x > 1e-12 * x_end else 0
        if dx == 0:
            break
        new = np.array(grid.nodes(x + dx))
        Si, Sj = _side_areas(old, new, dx, False), _side_areas(old, new, dx, True)
        slide_i = 0.5 * (np.abs(Si[0, 1:]) + np.abs(Si[0, :-1])) / dx
        slide_j = 0.5 * (np.abs(Sj[0, :, 1:]) + np.abs(Sj[0, :, :-1])) / dx
        new_area = cell_area(new)
        net, wall = fluxes(W, Si, Sj)
        W1 = _steady_state((m - net) / new_area, H, gamma)
        net1, wall1 = fluxes(W1, Si, Sj)
        m = m - 0.5 * (net + net1)
        W = _steady_state(m / new_area, H, gamma)
        m = _axial_flux(W, gamma * W[0] / _sound_squared(W, H, gamma)) * new_area  # the same, except at the limits
        nodes = old[0, 0] + new[0, 0]
        y_wall, x_wall = 0.25 * (nodes[1:] + nodes[:-1]), x + 0.5 * dx
        old, area, x = new, new_area, x + dx

        push = -(np.maximum(0.5 * (wall + wall1), lowest_pressure) - 1) * Si[:, 0]  # Si points away from the body
        force = force + push.sum(axis=1)
        moment = moment + np.sum(y_wall * push[0] - x_wall * push[1])
        lower = lower + np.where(Si[1, 0] < 0, push, 0).sum(axis=1)
        lowest = min(lowest, float(np.sqrt((W[1]**2 / _sound_squared(W, H, gamma)).min())))
        if x >= next_save or x_end - x <= 1e-12 * x_end:
            if np.abs(W[0, -1] - 1).max() > 0.02:
                raise ValueError(f"the shock leaves the grid at x = {x:g}; give a larger depth")
            saves.append((x, new[0, 0], new[1, 0], wall1, force, lower, moment))
            next_save += (x_end - x_start) / n_save
    columns = [np.array(column) for column in zip(*saves)]
    return MarchResult(*columns, lowest, {"y": old[0], "z": old[1], **dict(zip("puvw", W))})
