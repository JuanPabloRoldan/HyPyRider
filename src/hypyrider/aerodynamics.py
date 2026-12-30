"""
Lift, drag and size of a waverider at its design point.

The lower surface comes from build_lower_surface(). The upper surface is either
freestream-aligned, running straight back from the leading edge at freestream
pressure, or an expansion surface from build_expansion_surface(). The base is at
freestream pressure, the usual assumption for comparing shapes, so it adds no
drag. In flight the base pressure is lower, which favours a smaller base.

Skin friction follows the reference temperature method. The turbulent law and
the reference temperature are Eqs. (2.2) to (2.4) of Cockrell, NASA-TM-109739
(1994); the laminar law is the Blasius solution. Both use local edge conditions.
"""
from dataclasses import dataclass

import numpy as np

from hypyrider.atmosphere import R_AIR, standard_atmosphere
from hypyrider.oblique_shock_solver import ObliqueShockSolver
from hypyrider.upper_surface import freestream_surface


@dataclass(frozen=True)
class FlightCondition:
    """
    Freestream, wall and boundary-layer state. SI units.

    transition_reynolds is the Reynolds number, from edge conditions and
    distance behind the leading edge, at which the boundary layer turns
    turbulent. Use 0 for fully turbulent and np.inf for fully laminar.
    """
    M: float
    p: float
    T: float
    gamma: float = 1.4
    T_wall: float = 1000.0
    transition_reynolds: float = 0.0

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


def _mean_shear(s_start, s_end, p, T, M, condition):
    """
    Mean wall shear stress (Pa) between two distances from the leading edge.

    The local law, tau ~ s^-n, is averaged exactly because it is singular at
    the leading edge.
    """
    T_ref = T * (1 + 0.032 * M**2 + 0.58 * (condition.T_wall / T - 1))
    rho_ref = p / (R_AIR * T_ref)
    u = M * np.sqrt(condition.gamma * R_AIR * T)
    unit_re = rho_ref * u / viscosity(T_ref)

    def mean(coefficient, n):
        power = (s_end**(1 - n) - s_start**(1 - n)) / ((1 - n) * (s_end - s_start))
        return coefficient * unit_re**-n * power * 0.5 * rho_ref * u**2

    edge_re = p / (R_AIR * T) * u / viscosity(T) * 0.5 * (s_start + s_end)
    return np.where(edge_re < condition.transition_reynolds, mean(0.664, 0.5), mean(0.0592, 0.2))


def _cells(grid):
    """Area vectors (either sign), centres and unit streamwise vectors of the cells of a grid."""
    a, b, d, c = grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]
    stream = (b - a) + (c - d)
    length = np.linalg.norm(stream, axis=-1, keepdims=True)
    return 0.5 * np.cross(c - a, d - b), 0.25 * (a + b + c + d), stream / np.where(length > 0, length, 1)


def _friction_force(grid, area, stream, p, T, M, condition):
    """Friction force vector on a surface, given edge conditions per cell."""
    steps = np.linalg.norm(np.diff(grid, axis=1), axis=-1)
    s = np.cumsum(np.pad(steps, ((0, 0), (1, 0))), axis=1)
    s = 0.5 * (s[:-1] + s[1:])  # along the middle of each strip of cells
    tau = _mean_shear(s[:, :-1], s[:, 1:], p, T, M, condition)
    return np.sum((tau * np.linalg.norm(area, axis=-1))[..., None] * stream, axis=(0, 1))


def analyze(surface, condition, upper=None):
    """
    Forces and size of the whole vehicle, both halves included.

    Parameters
    ----------
    surface : LowerSurface
        From build_lower_surface(), in metres, for the same Mach number and
        gamma as the condition. The leading edge must start at z = 0.
    condition : FlightCondition
    upper : UpperSurface
        From build_expansion_surface(), for the same lower surface, Mach number
        and gamma. Leave out for a freestream-aligned upper surface.

    Returns
    -------
    dict of float
        CL, CD, CD_pressure, CD_friction, L_D (on planform area); length, span,
        thickness (at the base, on the centreline), planform_area, wetted_area
        (without the base), base_area, volume, and volumetric_efficiency =
        volume^(2/3) / planform_area.
    """
    lower = surface.grid
    leading_edge = lower[:, 0]
    if abs(leading_edge[0, 2]) > 1e-9 * lower[-1, -1, 0]:
        raise ValueError("the leading edge must start on the centreline, z = 0")
    if upper is None:
        upper = freestream_surface(surface, condition.M)
    upper_M = upper.cell_mach()
    upper_T = condition.T * (1 + 0.5 * (condition.gamma - 1) * condition.M**2) / (
        1 + 0.5 * (condition.gamma - 1) * upper_M**2)
    upper_p = condition.p * (upper_T / condition.T)**(condition.gamma / (condition.gamma - 1))
    upper = upper.grid

    lower_area, lower_centre, lower_stream = _cells(lower)
    upper_area, upper_centre, upper_stream = _cells(upper)
    lower_area = lower_area * -np.sign(lower_area[..., 1:2].sum())
    upper_area = upper_area * np.sign(upper_area[..., 1:2].sum())

    # Edge conditions on the lower surface, from the ray angle
    table = surface.flow_table
    rays = table["Theta (radians)"].values
    ray = np.arctan2(np.hypot(lower_centre[..., 1], lower_centre[..., 2]), lower_centre[..., 0])
    shock = ObliqueShockSolver(condition.gamma).calculate_post_shock_conditions(condition.M, rays[-1])

    def behind_shock(ratio):
        return np.interp(ray, rays, table[ratio]) / table[ratio].iloc[-1]

    p = condition.p * shock["P2_P1"] * behind_shock("P/P0")
    T = condition.T * shock["T2_T1"] * behind_shock("T/T0")
    M = np.interp(ray, rays, table["Mach"])

    pressure = -np.sum((p - condition.p)[..., None] * lower_area
                       + (upper_p - condition.p)[..., None] * upper_area, axis=(0, 1))
    friction = (_friction_force(lower, lower_area, lower_stream, p, T, M, condition)
                + _friction_force(upper, upper_area, upper_stream, upper_p, upper_T, upper_M, condition))

    # Divergence theorem over the closed half; the centreplane z = 0 adds nothing
    base = np.stack([lower[:, -1], upper[:, -1]], axis=1)
    base_area, base_centre, _ = _cells(base)
    base_area = np.abs(base_area)  # points along +x
    volume = 2 / 3 * sum(np.sum(area * centre) for area, centre in (
        (lower_area, lower_centre), (upper_area, upper_centre), (base_area * [1, 0, 0], base_centre)))

    planform = 2 * upper_area[..., 1].sum()
    wetted = 2 * (np.linalg.norm(lower_area, axis=-1).sum() + np.linalg.norm(upper_area, axis=-1).sum())
    scale = 2 / (condition.dynamic_pressure * planform)
    CD_pressure, CD_friction = pressure[0] * scale, friction[0] * scale
    CL, CD = (pressure[1] + friction[1]) * scale, CD_pressure + CD_friction
    return {"CL": CL, "CD": CD, "CD_pressure": CD_pressure, "CD_friction": CD_friction, "L_D": CL / CD,
            "length": np.ptp(lower[..., 0]), "span": 2 * leading_edge[:, 2].max(),
            "thickness": base[0, 1, 1] - base[0, 0, 1], "planform_area": planform, "wetted_area": wetted,
            "base_area": 2 * base_area[..., 0].sum(),
            "volume": volume, "volumetric_efficiency": volume**(2 / 3) / planform}
