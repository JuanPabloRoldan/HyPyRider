"""
Flaps at the back of a waverider, for pitch control.

A flap is a wedge behind the base, hinged at the end of the lower surface. Its
lower face carries on from the lower surface, or climbs to a trailing edge
higher up. Its upper face runs from the back of the upper surface to that
trailing edge, so the flap also closes the base in front of it.

Each strip of a face turns the flow that arrives from the surface ahead of it,
through a weak oblique shock or a Prandtl-Meyer expansion. A face never gets
less than the pressure on the base (FlightCondition.base_pressure_ratio), so
with the default of 1 a flap gains nothing from suction.

This is a two-dimensional estimate: it leaves out the flow around the ends of
the flap, the lift that a separated boundary layer costs, and hinge gaps.
separates() says when to distrust it. How it compares with wind tunnels is in
docs/limits.md.
"""
from dataclasses import dataclass, replace

import numpy as np

from hypyrider.aerodynamics import _cells, _distance, _load, _mean_shear, viscosity
from hypyrider.atmosphere import R_AIR
from hypyrider.oblique_shock_solver import ObliqueShockSolver


@dataclass(frozen=True)
class Flap:
    """
    A pair of flaps, one on each side.

    chord is the length of the lower face over the length of the vehicle. inner
    and outer are where the flap starts and ends, over the half-span at the
    base; inner = 0 makes one flap across the centreline. deflection_deg is
    positive with the trailing edge down, which pitches the nose down.
    trailing_edge is the height of the trailing edge without deflection: 0 in
    line with the lower surface, 1 at the height of the upper surface.
    """
    chord: float
    inner: float = 0.0
    outer: float = 1.0
    deflection_deg: float = 0.0
    trailing_edge: float = 0.0

    def __post_init__(self):
        if not self.chord > 0 or not 0 <= self.inner < self.outer <= 1 or not 0 <= self.trailing_edge <= 1:
            raise ValueError("a flap needs chord > 0, 0 <= inner < outer <= 1 and 0 <= trailing_edge <= 1")

    def deflected(self, deflection_deg):
        return replace(self, deflection_deg=float(deflection_deg))


def _expanded(M, angle, gamma):
    """Mach number after a Prandtl-Meyer expansion through an angle (radians); nearly a vacuum beyond the largest."""
    k = np.sqrt((gamma + 1) / (gamma - 1))

    def nu(beta):
        return k * np.arctan(beta / k) - np.arctan(beta)

    start = np.sqrt(M**2 - 1)
    target = nu(start) + angle
    low, high = np.log(start), np.full_like(start, np.log(1e5))
    for _ in range(60):
        middle = 0.5 * (low + high)
        below = nu(np.exp(middle)) < target
        low, high = np.where(below, middle, low), np.where(below, high, middle)
    return np.sqrt(1 + np.exp(2 * low))


def turn(M, angle, gamma=1.4):
    """
    Supersonic flow turned by a corner.

    Parameters
    ----------
    M : array of float
        Mach number ahead of the corner.
    angle : array of float
        Turning angle in radians: positive into the flow (weak oblique shock),
        negative away from it (Prandtl-Meyer expansion, down to a vacuum).

    Returns
    -------
    tuple of np.ndarray
        p2 / p1, T2 / T1 and the Mach number behind the corner.

    Raises
    ------
    ValueError
        If the flow is not supersonic or the shock detaches.
    """
    M, angle = (a.astype(float) for a in np.broadcast_arrays(M, angle))
    if np.any(M <= 1):
        raise ValueError(f"the flow ahead of a flap must be supersonic, got Mach {M.min():.2f}")
    p, T, M2 = np.ones_like(M), np.ones_like(M), M.copy()

    into = angle > 1e-7
    if into.any():
        # Closed-form weak-shock root of the oblique shock relation
        m, tan = M[into]**2, np.tan(angle[into])
        a, b = 1 + 0.5 * (gamma - 1) * m, 1 + 0.5 * (gamma + 1) * m
        square = (m - 1)**2 - 3 * a * b * tan**2
        detached = f"the shock detaches from a flap that turns the flow by {np.degrees(angle.max()):.1f} deg"
        if np.any(square <= 0):
            raise ValueError(detached)
        root = np.sqrt(square)
        cosine = ((m - 1)**3 - 9 * a * (a + 0.25 * (gamma + 1) * m**2) * tan**2) / root**3
        if np.any(cosine < -1):
            raise ValueError(detached)
        third = (4 * np.pi + np.arccos(np.minimum(cosine, 1))) / 3
        shock_angle = np.arctan((m - 1 + 2 * root * np.cos(third)) / (3 * a * tan))
        shock = ObliqueShockSolver(gamma).calculate_post_shock_conditions(M[into], shock_angle)
        p[into], T[into], M2[into] = shock["P2_P1"], shock["T2_T1"], shock["M2"]

    away = angle < -1e-7
    if away.any():
        M2[away] = _expanded(M[away], -angle[away], gamma)
        T[away] = (1 + 0.5 * (gamma - 1) * M[away]**2) / (1 + 0.5 * (gamma - 1) * M2[away]**2)
        p[away] = T[away]**(gamma / (gamma - 1))
    return p, T, M2


def separates(M, angle, reynolds, transition_reynolds, gamma=1.4):
    """
    Whether the boundary layer separates ahead of a compression corner.

    Turbulent: the corner angle at which separation starts, as measured at
    Mach 1.6 to 4 and the highest Reynolds number of Kuehn, NASA Memo 1-21-59A
    (1959), Figs. 9 and 11. The angle grows with Mach number. The value at
    Mach 4, 24 deg, is kept above it, which is on the safe side: at Mach 8 a
    30 deg flap had no separation at the highest Reynolds number of NASA
    TN D-4308 (1968).

    Laminar: if the pressure rise is more than that of a laminar separated
    region, Cp = 1.87 ((M^2 - 1) Re)^(-1/4). That is the curve of Hakkinen et
    al. in Fig. 28 of NASA TN D-4308, which goes through data at Mach 2 to 14.
    A flap needs only a degree or two to exceed it.

    Parameters
    ----------
    M, angle, reynolds : array of float
        Edge Mach number, turning angle (radians), and Reynolds number at the corner from
        edge conditions and the distance to the leading edge.
    transition_reynolds : float
        See FlightCondition.
    """
    M, angle, reynolds = np.broadcast_arrays(M, np.maximum(angle, 0), reynolds)
    limit = np.radians(np.interp(M, [1.6, 2.0, 2.5, 3.0, 3.5, 4.0], [12.5, 15, 16.8, 18.6, 21, 24]))
    Cp = (turn(M, angle, gamma)[0] - 1) / (0.5 * gamma * M**2)
    plateau = 1.87 * ((M**2 - 1) * np.maximum(reynolds, 1))**-0.25
    return np.where(reynolds < transition_reynolds, Cp > plateau, angle > limit)


def _faces(flap, lower, upper, length, n):
    """
    Corner points and flow directions of a flap on the right-hand side.

    Returns the grids of the lower and the upper face (n strips, one cell each),
    the grid of the base they cover, and the unit vectors of the flow that
    arrives at each strip, below and above.
    """
    def at(z, grid, values):
        order = np.argsort(grid[:, -1, 2], kind="stable")
        z_grid = grid[order, -1, 2]
        return np.stack([np.interp(z, z_grid, v[order]) for v in values.T], axis=-1)

    def direction(grid):
        """Of the last cells of each streamline; those of a sharp wingtip have no length."""
        step = grid[:, -1] - grid[:, -2]
        size = np.linalg.norm(step, axis=1)
        good = size > 1e-9 * length
        unit = step[good] / size[good, None]
        return unit[np.minimum(np.cumsum(good) - 1, good.sum() - 1).clip(0)]

    half_span = min(lower[:, -1, 2].max(), upper[:, -1, 2].max())
    z = np.linspace(flap.inner, flap.outer, n + 1) * half_span
    hinge, top = at(z, lower, lower[:, -1]), at(z, upper, upper[:, -1])
    flow_below, flow_above = at(z, lower, direction(lower)), at(z, upper, direction(upper))
    flow_below, flow_above = (v / np.linalg.norm(v, axis=1, keepdims=True) for v in (flow_below, flow_above))
    climb = flap.trailing_edge * (top - hinge)[:, 1] / (flap.chord * length)
    if climb.max() > 0.7:  # 45 deg
        raise ValueError("the flap is too short for its trailing edge to be that high; lengthen it or lower "
                         "trailing_edge")
    climb = np.arcsin(np.maximum(climb, 0))
    d = np.radians(flap.deflection_deg) - climb
    x, y, side = flow_below.T
    chordwise = np.stack([x * np.cos(d) + y * np.sin(d), y * np.cos(d) - x * np.sin(d), side], axis=1)
    back = hinge + flap.chord * length * chordwise

    def middle(v):
        v = 0.5 * (v[1:] + v[:-1])
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    return (np.stack([hinge, back], axis=1), np.stack([top, back], axis=1), np.stack([hinge, top], axis=1),
            middle(flow_below), middle(flow_above), z)


def flap_load(flap, lower, upper, below, above, condition, length, n=24):
    """
    Loads on the right-hand flap.

    Parameters
    ----------
    flap : Flap
    lower, upper : array of float
        Grids of the two surfaces of the waverider.
    below, above : tuple of np.ndarray
        Pressure (Pa), temperature (K) and Mach number in the last cell of
        each streamline of the two surfaces.
    condition : FlightCondition
    length : float
        Of the vehicle.
    n : int
        Number of strips.

    Returns
    -------
    dict
        "pressure" and "friction", see aerodynamics._load(); "covered", the
        load that the base pressure no longer puts on the base, to subtract;
        "separation", whether the boundary layer separates on any strip.
    """
    face_below, face_above, base, flow_below, flow_above, z = _faces(flap, lower, upper, length, n)
    middle_z = 0.5 * (z[1:] + z[:-1])
    floor = condition.base_pressure_ratio * condition.p
    pressure, friction, separation = np.zeros(4), np.zeros(4), False
    for face, flow, state, grid, up in ((face_below, flow_below, below, lower, -1),
                                        (face_above, flow_above, above, upper, 1)):
        area, centre, stream = _cells(face)
        area, centre, stream = area[:, 0], centre[:, 0], stream[:, 0]
        area = area * up * np.sign(area[:, 1].sum())
        size = np.linalg.norm(area, axis=1)
        cells_z = 0.5 * (grid[1:, -1, 2] + grid[:-1, -1, 2])
        p1, T1, M1 = (np.interp(middle_z, cells_z, values) for values in state)
        angle = np.arcsin(np.clip(-np.sum(flow * area, axis=1) / size, -1, 1))
        p_ratio, T_ratio, M2 = turn(M1, angle, condition.gamma)
        attached = p_ratio * p1 >= floor
        p = np.maximum(p_ratio * p1, floor)
        pressure += _load(((condition.p - p)[:, None] * area), centre)

        start = np.interp(middle_z, cells_z, _distance(grid)[:, -1])
        chord = np.linalg.norm(0.5 * (face[1:, 1] + face[:-1, 1] - face[1:, 0] - face[:-1, 0]), axis=1)
        shear = _mean_shear(start, start + chord, p, T_ratio * T1, M2, condition)
        friction += _load((shear * attached * size)[:, None] * stream, centre)

        speed = M1 * np.sqrt(condition.gamma * R_AIR * T1)
        reynolds = p1 / (R_AIR * T1) * speed * start / viscosity(T1)
        separation |= bool(separates(M1, angle, reynolds, condition.transition_reynolds, condition.gamma).any())

    area, centre, _ = _cells(base)
    covered = (condition.p - floor) * np.abs(area[:, 0, :1]) * [1, 0, 0]
    return {"pressure": pressure, "friction": friction, "covered": _load(covered, centre[:, 0]),
            "separation": separation}
