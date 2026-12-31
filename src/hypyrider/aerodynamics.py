"""
Lift, drag and size of a waverider.

The lower surface comes from build_lower_surface(). The upper surface is
freestream-aligned, running straight back from the leading edge at freestream
pressure, unless add_expansion_surface() has shaped it. The base is at freestream
pressure unless FlightCondition.base_pressure_ratio says otherwise. That is the
usual assumption for comparing shapes, but a real base adds drag.

Skin friction follows the reference temperature method. The turbulent law and
the reference temperature are Eqs. (2.2) to (2.4) of Cockrell, NASA-TM-109739
(1994); the laminar law is the Blasius solution. Both use local edge conditions.

A blunt leading edge is treated as a swept cylinder. The flow along it is
dropped, and modified Newtonian pressure uses the Mach number normal to it
(Penland, NACA TN 3861, 1957). Its friction is left out.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from hypyrider.atmosphere import R_AIR, standard_atmosphere
from hypyrider.oblique_shock_solver import ObliqueShockSolver


@dataclass(frozen=True)
class FlightCondition:
    """
    Freestream, wall and boundary-layer state. SI units.

    transition_reynolds is the Reynolds number, from edge conditions and
    distance behind the leading edge, at which the boundary layer turns
    turbulent. Use 0 for fully turbulent and np.inf for fully laminar.

    base_pressure_ratio is the pressure on the base over freestream pressure.
    1 leaves out base drag. 1 - gamma / 2 (0.3 in air) is the estimate
    Cp = -1 / M^2 at every Mach number, which NASA TN D-2761 (1965) recommends
    for turbulent boundary layers at high Mach number. 0 is a vacuum.
    """
    M: float
    p: float
    T: float
    gamma: float = 1.4
    T_wall: float = 1000.0
    transition_reynolds: float = 0.0
    base_pressure_ratio: float = 1.0

    @classmethod
    def at_altitude(cls, M, altitude, **kwargs):
        """Condition in the 1976 standard atmosphere at a geometric altitude (m)."""
        T, p = standard_atmosphere(altitude)
        return cls(M=M, p=p, T=T, **kwargs)

    @property
    def dynamic_pressure(self):
        return 0.5 * self.gamma * self.p * self.M**2


def viscosity(T):
    """Sutherland's law for air (Pa s), with the constants of NASA CR-189586, Eq. (51)."""
    return 1.716e-5 * (T / 273.1)**1.5 * (273.1 + 110) / (T + 110)


def reference_state(p, T, M, condition):
    """Density and viscosity at the reference temperature, and the edge velocity."""
    T_ref = T * (1 + 0.032 * M**2 + 0.58 * (condition.T_wall / T - 1))
    return p / (R_AIR * T_ref), viscosity(T_ref), M * np.sqrt(condition.gamma * R_AIR * T)


def _mean_shear(s_start, s_end, p, T, M, condition):
    """
    Mean wall shear stress (Pa) between two distances from the leading edge.

    The local law, tau ~ s^-n, is averaged exactly because it is singular at
    the leading edge.
    """
    rho_ref, mu_ref, u = reference_state(p, T, M, condition)
    unit_re = rho_ref * u / mu_ref

    def mean(coefficient, n):
        power = (s_end**(1 - n) - s_start**(1 - n)) / ((1 - n) * (s_end - s_start))
        return coefficient * unit_re**-n * power * 0.5 * rho_ref * u**2

    edge_re = p / (R_AIR * T) * u / viscosity(T) * 0.5 * (s_start + s_end)
    return np.where(edge_re < condition.transition_reynolds, mean(0.664, 0.5), mean(0.0592, 0.2))


def stagnation_pressure_coefficient(M, gamma=1.4):
    """(stagnation pressure behind a normal shock - p) / q, or without the shock below Mach 1."""
    M = np.asarray(M, dtype=float)
    M2 = np.maximum(M, 1)**2
    behind_shock = (((gamma + 1)**2 * M2 / (4 * gamma * M2 - 2 * (gamma - 1)))**(gamma / (gamma - 1))
                    * (1 - gamma + 2 * gamma * M2) / (gamma + 1))
    ratio = np.where(M > 1, behind_shock, (1 + 0.5 * (gamma - 1) * M**2)**(gamma / (gamma - 1)))
    return (ratio - 1) / (0.5 * gamma * M**2)


def cylinder_pressure(phi, floor):
    """
    Pressure around a cylinder in supersonic crossflow, over that on its stagnation line.

    Modified Newtonian pressure plus a term fitted to numerical solutions of the
    Euler equations at crossflow Mach numbers of 2 to 10 (largest error 0.018).
    Newtonian pressure alone is too low beyond 40 deg.

    Parameters
    ----------
    phi : array of float
        Angle in radians from the stagnation line. The shadow side, beyond 90 deg, gets the value at 90 deg.
    floor : array of float
        Freestream pressure over stagnation-line pressure.

    Returns
    -------
    The pressure ratio and how fast it falls with phi (per radian).
    """
    phi = np.clip(phi, 0, 0.5 * np.pi)
    sin, cos = np.sin(phi), np.cos(phi)
    low_mach = np.minimum(floor, 0.18)  # the value at Mach 2
    a, b = 0.089 - 0.627 * low_mach, 0.046 + 1.118 * low_mach
    ratio = floor + (1 - floor) * (cos**2 + sin**4 * (a + b * cos))
    return ratio, (1 - floor) * sin * (2 * cos - 4 * sin**2 * cos * (a + b * cos) + b * sin**4)


def _wind(alpha_deg):
    """Unit vector of the freestream, seen from the vehicle."""
    return np.array([np.cos(np.radians(alpha_deg)), np.sin(np.radians(alpha_deg)), 0])


def _edge_cells(edge, condition, alpha_deg=0.0):
    """Area vectors, pointing out, and pressure coefficients of the cells of a blunt leading edge."""
    area, _, _ = _cells(edge)
    area = area * -np.sign(area[..., 0].sum())
    along = np.diff(edge, axis=0)
    along = 0.5 * (along[:, :-1] + along[:, 1:])
    wind = _wind(alpha_deg)
    cos_sweep = np.sqrt(1 - (along @ wind / np.linalg.norm(along, axis=-1))**2)
    phi = np.arccos(np.clip(-(area @ wind) / np.linalg.norm(area, axis=-1) / cos_sweep, 0, 1))
    M_normal, half_gamma = condition.M * cos_sweep, 0.5 * condition.gamma
    stagnation = 1 + half_gamma * M_normal**2 * stagnation_pressure_coefficient(M_normal, condition.gamma)
    Cp = (stagnation * cylinder_pressure(phi, 1 / stagnation)[0] - 1) / (half_gamma * condition.M**2)
    return area, Cp


def _load(force, centre):
    """Total of forces that act at given points: x, y, z, and the nose-up moment about the origin."""
    moment = centre[..., 1] * force[..., 0] - centre[..., 0] * force[..., 1]
    return np.array([*(force[..., i].sum() for i in range(3)), moment.sum()])


def _edge_force(edge, condition, alpha_deg=0.0):
    """Pressure load, over q, on a blunt leading edge; see _load()."""
    area, Cp = _edge_cells(edge, condition, alpha_deg)
    return _load(-Cp[..., None] * area, _cells(edge)[1])


def _cells(grid):
    """Area vectors (either sign), centres and unit streamwise vectors of the cells of a grid."""
    a, b, d, c = grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]
    stream = (b - a) + (c - d)
    length = np.linalg.norm(stream, axis=-1, keepdims=True)
    return 0.5 * np.cross(c - a, d - b), 0.25 * (a + b + c + d), stream / np.where(length > 0, length, 1)


def _centroids(grid):
    """Centres of area of flat cells. The mean of the corners in _cells() is off for a tapered cell."""
    a, b, d, c = grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]
    first, second = (np.linalg.norm(np.cross(p - a, q - a), axis=-1, keepdims=True) for p, q in ((b, c), (c, d)))
    total = first + second
    return a + ((b - a + c - a) * first + (c - a + d - a) * second) / (3 * np.where(total > 0, total, 1))


def _distance(grid):
    """Distance from the leading edge to each cell boundary, along the middle of each strip of cells."""
    steps = np.linalg.norm(np.diff(grid, axis=1), axis=-1)
    s = np.cumsum(np.pad(steps, ((0, 0), (1, 0))), axis=1)
    return 0.5 * (s[:-1] + s[1:])


def _friction_force(grid, area, centre, stream, p, T, M, condition):
    """Friction load on a surface, given edge conditions per cell; see _load()."""
    s = _distance(grid)
    tau = _mean_shear(s[:, :-1], s[:, 1:], p, T, M, condition)
    return _load((tau * np.linalg.norm(area, axis=-1))[..., None] * stream, centre)


def _steepest_descent(upper_area):
    """Largest angle (degrees) by which cells of the upper surface fall away from the freestream."""
    size = np.linalg.norm(upper_area, axis=-1)
    keep = size > 1e-9 * size.max()  # a sharp wingtip has collapsed cells
    return float(np.degrees(np.arcsin(upper_area[keep][:, 0] / size[keep]).max()))


def upper_grid(surface):
    """Grid of the upper surface. A freestream-aligned one has as many cells as the lower surface."""
    if surface.upper is not None:
        return surface.upper.grid
    lower, start = surface.grid, surface.upper_edge
    x_base = lower[0, -1, 0]
    chord = x_base - lower[:, :1, 0]
    along = np.divide(lower[..., 0] - lower[:, :1, 0], chord, out=np.zeros(lower.shape[:2]), where=chord > 0)
    upper = np.repeat(start[:, None], lower.shape[1], axis=1)
    upper[..., 0] += along * (x_base - start[:, :1])
    return upper


def check_design(surface, condition, flow=None):
    """
    Raises a ValueError unless the surface, the condition and the flow belong together.

    Without a flow the condition must be the design point. With one, the flow
    must be that of the surface, and only the gas must be the same.
    """
    design, theta_s = surface.flow_table.attrs, surface.flow_table["Theta (radians)"].iloc[-1]
    if not np.isclose(condition.gamma, design["gamma"]):
        raise ValueError(f"the surface was built for gamma = {design['gamma']:g}, not {condition.gamma:g}")
    if flow is None:
        if not np.isclose(condition.M, design["M"]):
            raise ValueError(f"the surface was built for Mach {design['M']:g}, not {condition.M:g}; away from the "
                             "design point, give its OffDesignFlow")
    elif not np.allclose([flow.M_design, flow.gamma, flow.ray[-1]], [design["M"], design["gamma"], theta_s]):
        raise ValueError(f"the flow is not that of this surface, which was built for Mach {design['M']:g} and a shock "
                         f"angle of {np.degrees(theta_s):.2f} deg")


def lower_edge_conditions(surface, points, condition):
    """
    Pressure (Pa), temperature (K) and Mach number on the lower surface at the design point.

    points are positions relative to the vertex of the cone, as from surface.from_vertex().
    """
    table = surface.flow_table
    rays = table["Theta (radians)"].values
    ray = np.arctan2(np.hypot(points[..., 1], points[..., 2]), points[..., 0])
    shock = ObliqueShockSolver(condition.gamma).calculate_post_shock_conditions(condition.M, rays[-1])

    def behind_shock(ratio):
        return np.interp(ray, rays, table[ratio]) / table[ratio].iloc[-1]

    return (condition.p * shock["P2_P1"] * behind_shock("P/P0"),
            condition.T * shock["T2_T1"] * behind_shock("T/T0"),
            np.interp(ray, rays, table["Mach"]))


def upper_edge_conditions(surface, condition):
    """Pressure (Pa), temperature (K) and Mach number in each cell of the upper surface, at the design point."""
    shape, gamma = tuple(n - 1 for n in surface.grid.shape[:2]), condition.gamma
    if surface.upper is None:
        return tuple(np.full(shape, value) for value in (condition.p, condition.T, condition.M))
    nodes = surface.upper.M
    if not np.allclose(nodes[:, 0], condition.M):
        raise ValueError(f"the upper surface was built for Mach {nodes[0, 0]:g}, not {condition.M:g}")
    M = 0.25 * (nodes[:-1, :-1] + nodes[:-1, 1:] + nodes[1:, :-1] + nodes[1:, 1:])
    T_ratio = (1 + 0.5 * (gamma - 1) * condition.M**2) / (1 + 0.5 * (gamma - 1) * M**2)
    return condition.p * T_ratio**(gamma / (gamma - 1)), condition.T * T_ratio, M


def analyze(surface, condition, flow=None, alpha_deg=0.0, leakage=True, flap=None):
    """
    Forces and size of the whole vehicle, both halves included.

    Parameters
    ----------
    surface : LowerSurface
        From build_lower_surface() or blunt_leading_edge(), in metres, for the
        same Mach number and gamma as the condition. The leading edge must
        start at z = 0. With an upper surface from add_expansion_surface(),
        that one is used.
    condition : FlightCondition
    flow : OffDesignFlow
        Of the same waverider. Needed away from the design Mach number and at
        incidence. Without it the condition must be the design point.
    alpha_deg : float
        Angle of attack; positive raises the pressure on the lower surface.
        Lift and drag are across and along the freestream.
    leakage : bool
        Reduce the pressure forces for the pressure that escapes around the
        leading edge below the design Mach number, see leakage_factors().
        Only with a flow. Below half the design Mach number there is no such
        estimate, and only False works.
    flap : Flap
        Adds the loads on a pair of flaps behind the base, see hypyrider.flaps.
        Areas, length and volume stay those of the vehicle without them.

    Returns
    -------
    dict of float
        CL, CD, CD_pressure, CD_friction, L_D (on planform area); CD_edge, the
        part of CD_pressure on a blunt leading edge (its friction is in
        CD_friction); CD_base, the part on the
        base; upper_angle, the steepest descent of the upper surface against
        the freestream (degrees); length, span,
        thickness (at the base, on the centreline), planform_area, wetted_area
        (without the base), base_area, volume, and volumetric_efficiency =
        volume^(2/3) / planform_area.

        For the pitching moment, distances are fractions of the length from the
        nose, on the top of the centreline: x back, y up. CN and CA are the
        forces along y and x. Cm is the moment about the nose over
        q * planform_area * length, positive nose-up. x_cp is the centre of
        pressure, where the force crosses y = 0. x_centroid and y_centroid are
        the centroid of the volume, which is the centre of gravity if the
        density is uniform.

        With a flap also flap_separation: True if the boundary layer is likely
        to separate at it, which the loads do not allow for.

    Raises
    ------
    ValueError
        If the surface, condition and flow do not belong together, or the
        condition is out of reach of one of the methods.
    """
    # These modules build on this one
    from hypyrider.flaps import flap_load
    from hypyrider.heating import edge_friction
    from hypyrider.leakage import leakage_factors
    from hypyrider.upper_surface import off_design_upper_conditions

    if alpha_deg and flow is None:
        raise ValueError("incidence needs the off-design flow")
    check_design(surface, condition, flow)
    lower = surface.grid
    upper_edge, x_base = surface.upper_edge, lower[0, -1, 0]
    if abs(lower[0, 0, 2]) > 1e-9 * x_base:
        raise ValueError("the leading edge must start on the centreline, z = 0")
    upper = upper_grid(surface)

    lower_area, lower_centre, lower_stream = _cells(lower)
    upper_area, upper_centre, upper_stream = _cells(upper)
    lower_area = lower_area * -np.sign(lower_area[..., 1:2].sum())
    upper_area = upper_area * np.sign(upper_area[..., 1:2].sum())

    if flow is None:
        p, T, M = lower_edge_conditions(surface, surface.from_vertex(lower_centre), condition)
        upper_p, upper_T, upper_M = upper_edge_conditions(surface, condition)
    else:
        p, T, M = flow.cell_conditions(surface.from_vertex(lower_centre), condition, alpha_deg)
        upper_p, upper_T, upper_M = off_design_upper_conditions(surface, condition, alpha_deg)
    pressure = (_load((condition.p - p)[..., None] * lower_area, lower_centre)
                + _load((condition.p - upper_p)[..., None] * upper_area, upper_centre))
    friction = (_friction_force(lower, lower_area, lower_centre, lower_stream, p, T, M, condition)
                + _friction_force(upper, upper_area, upper_centre, upper_stream, upper_p, upper_T, upper_M, condition))

    # Divergence theorem over the closed half; the centreplane z = 0 adds nothing
    base = np.stack([lower[:, -1], upper[:, -1]], axis=1)
    base_area, _, _ = _cells(base)
    base_centre = _centroids(base)
    base_area = np.abs(base_area)  # points along +x
    faces = [(lower_area, lower_centre), (upper_area, upper_centre), (base_area * [1, 0, 0], base_centre)]
    planform = 2 * upper_area[..., 1].sum()
    wetted = 2 * (np.linalg.norm(lower_area, axis=-1).sum() + np.linalg.norm(upper_area, axis=-1).sum())
    edge_force = np.zeros(4)
    if surface.edge is not None:
        edge_area, edge_centre, _ = _cells(surface.edge)
        edge_area = edge_area * -np.sign(edge_area[..., 0].sum())
        faces.append((edge_area, edge_centre))  # the flat wingtip lies in a plane through the axis and adds nothing
        planform += 2 * np.maximum(edge_area[..., 1], 0).sum()
        wetted += 2 * np.linalg.norm(edge_area, axis=-1).sum()
        edge_force = _edge_force(surface.edge, condition, alpha_deg) * condition.dynamic_pressure
        pressure = pressure + edge_force
        friction = friction + edge_friction(surface, condition, alpha_deg)
    wind = _wind(alpha_deg)
    across = np.array([-wind[1], wind[0], 0])
    if flow is not None and leakage:
        lift_factor, drag_factor = leakage_factors(surface, condition.M, condition.gamma, alpha_deg)
        force = pressure[:3]
        pressure = np.append(lift_factor * (force @ across) * across + drag_factor * (force @ wind) * wind,
                             lift_factor * pressure[3])
    base_force = _load((1 - condition.base_pressure_ratio) * condition.p * base_area * [1, 0, 0], base_centre)
    pressure = pressure + base_force
    outline = np.concatenate([lower.reshape(-1, 3), upper_edge] + ([] if surface.edge is None else [*surface.edge]))
    length = np.ptp(outline[:, 0])
    extra = {}
    if flap is not None:
        load = flap_load(flap, lower, upper, tuple(v[:, -1] for v in (p, T, M)),
                         tuple(v[:, -1] for v in (upper_p, upper_T, upper_M)), condition, length)
        base_force = base_force - load["covered"]
        pressure = pressure + load["pressure"] - load["covered"]
        friction = friction + load["friction"]
        extra["flap_separation"] = load["separation"]
    total = pressure + friction

    # The integrals of 1, x and y over the volume. Faces in planes through the axis add nothing
    volume, *first_moments = (
        2 * sum(np.sum(np.sum(area * centre, axis=-1) * weight(centre)) for area, centre in faces)
        for weight in (lambda c: 1 / 3, lambda c: c[..., 0] / 4, lambda c: c[..., 1] / 4))
    nose = np.array([outline[:, 0].min(), upper_edge[0, 1]])
    centroid = (np.array(first_moments) / volume - nose) / length
    scale = 2 / (condition.dynamic_pressure * planform)
    CD_pressure, CD_friction = pressure[:3] @ wind * scale, friction[:3] @ wind * scale
    CL, CD = total[:3] @ across * scale, CD_pressure + CD_friction
    CA, CN = total[:2] * scale
    Cm = (total[3] * scale + nose[0] * CN - nose[1] * CA) / length
    return {"CL": CL, "CD": CD, "CD_pressure": CD_pressure, "CD_friction": CD_friction, "L_D": CL / CD,
            "CD_edge": edge_force[:3] @ wind * scale, "CD_base": base_force[:3] @ wind * scale,
            "CN": CN, "CA": CA, "Cm": Cm, "x_cp": -Cm / CN,
            "x_centroid": centroid[0], "y_centroid": centroid[1],
            "upper_angle": _steepest_descent(upper_area),
            "length": length, "span": 2 * outline[:, 2].max(),
            "thickness": base[0, 1, 1] - base[0, 0, 1], "planform_area": planform, "wetted_area": wetted,
            "base_area": 2 * base_area[..., 0].sum(),
            "volume": volume, "volumetric_efficiency": volume**(2 / 3) / planform, **extra}


def trim(surface, condition, flow, lift=None, lowest=-4.0, highest=12.0):
    """
    Angle of attack that gives a lift, or the best lift-to-drag ratio.

    Parameters
    ----------
    surface, condition, flow
        As for analyze().
    lift : float
        Lift of the whole vehicle in newtons. None finds the best L/D.
    lowest, highest : float
        Range of angles of attack to search, in degrees.

    Returns
    -------
    dict
        That of analyze(), plus alpha_deg.

    Raises
    ------
    ValueError
        If no angle in the range gives the lift.
    """
    if lift is None:
        def cost(alpha):
            return -analyze(surface, condition, flow, alpha)["L_D"]
        alpha = minimize_scalar(cost, bounds=(lowest, highest), method="bounded", options={"xatol": 0.01}).x
    else:
        def excess(alpha):
            result = analyze(surface, condition, flow, alpha)
            return result["CL"] * condition.dynamic_pressure * result["planform_area"] / lift - 1
        ends = excess(lowest), excess(highest)
        if ends[0] > 0 or ends[1] < 0:
            raise ValueError(f"at Mach {condition.M:g} no angle of attack from {lowest:g} to {highest:g} deg "
                             f"gives a lift of {lift:g} N")
        alpha = brentq(excess, lowest, highest, xtol=1e-4)
    return {**analyze(surface, condition, flow, alpha), "alpha_deg": float(alpha)}
