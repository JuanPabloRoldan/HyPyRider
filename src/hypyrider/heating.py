"""
Convective heating of a waverider.

The result is a film coefficient and a recovery enthalpy, never a heat flux:

    q = CH0 (h_r - h_w)

CH0 is for a wall without blowing, so a heat-shield code can apply its own
wall temperature, radiation and blowing. Enthalpies are zero at 298.15 K.

Surfaces: reference-temperature flat-plate laws with the Reynolds analogy
St = (cf / 2) Pr^(-2/3), as in NASA CR-189586, Eqs. (70) to (73). On the lower
surface the streamlines spread apart, which thins the boundary layer. The
distance from the leading edge is shortened to allow for that (Mangler's
transformation: s/3 laminar and s/2.25 turbulent on a sharp cone). At incidence
the crossflow spreads them further; see crossflow_spread().

Leading edge: a swept cylinder. Laminar flow is Fay and Riddell's cylinder
formula with a sweep correction fitted to the similarity equations of Reshotko
and Beckwith, NACA Report 1379 (1958). Turbulent flow uses the flat-plate law
with the running length of a spreading streamline.

Nose: the stagnation point of a sphere (Fay and Riddell, 1958), which is an
upper limit because the nose of a waverider is flatter than a sphere.

The gas is perfect, with constant specific heats.
"""
import numpy as np
import pandas as pd

from hypyrider.aerodynamics import (
    _cells,
    _distance,
    _load,
    _wind,
    check_design,
    cylinder_pressure,
    lower_edge_conditions,
    reference_state,
    stagnation_pressure_coefficient,
    upper_edge_conditions,
    upper_grid,
    viscosity,
)
from hypyrider.atmosphere import R_AIR
from hypyrider.upper_surface import off_design_upper_conditions

PRANDTL = 0.71
T_DATUM = 298.15  # K, where enthalpy is zero
LAMINAR, TURBULENT = 2.0, 1.25  # powers of the streamline spacing in running_length()
# Attachment-line Reynolds number above which turbulence from the nose or any
# large disturbance survives along the edge (Poll; NASA CR-189586, p. 15)
ATTACHMENT_LINE_LIMIT = 245.0


def _cp(condition):
    return condition.gamma / (condition.gamma - 1) * R_AIR


def _recovery_enthalpy(T, u, turbulent, condition):
    recovery = np.where(turbulent, PRANDTL**(1 / 3), PRANDTL**0.5)
    return _cp(condition) * (T - T_DATUM) + recovery * 0.5 * u**2


def running_length(s, spacing, power):
    """
    Length of the flat plate with the same local boundary layer.

    This is the integral of spacing^power ds from the start, over the local
    spacing^power. It assumes slowly varying edge conditions.

    Parameters
    ----------
    s : array of float
        (..., m + 1) distances along each streamline, starting where the
        boundary layer starts.
    spacing : array of float
        (..., m + 1) distance between neighbouring streamlines there, to any scale.
    power : float
        LAMINAR or TURBULENT.

    Returns
    -------
    np.ndarray
        (..., m) lengths at the middle of each step.
    """
    middle = 0.5 * (spacing[..., 1:] + spacing[..., :-1])
    first, last, mid = spacing[..., :-1]**power, spacing[..., 1:]**power, middle**power
    quarter = (0.5 * (spacing[..., :-1] + middle))**power
    step = np.diff(s, axis=-1)
    whole = np.cumsum(step * (first + 4 * mid + last) / 6, axis=-1)
    before = np.concatenate([np.zeros_like(whole[..., :1]), whole[..., :-1]], axis=-1)
    return (before + step * (first + 4 * quarter + mid) / 12) / mid


def crossflow_spread(radius, distance, driver):
    """
    Extra spreading of streamlines by the crossflow at incidence.

    Near a meridional plane the crossflow velocity grows in proportion to the
    angle phi around the axis. With K its growth rate over the streamwise
    velocity, the momentum equation in the phi direction and the spacing h are

        r dK/ds = -(K^2 + K dr/ds + driver),    d(ln h)/ds = (dr/ds + K) / r

    On a cone this settles at K^2 + K sin(theta) = -driver. K starts at zero.

    Parameters
    ----------
    radius, distance : array of float
        (..., m + 1) distance from the axis, and along the streamline, at the cell boundaries.
    driver : array of float
        (..., m) second derivative of pressure with phi, over (density times velocity squared), in the cells.

    Returns
    -------
    np.ndarray
        (..., m + 1) factor on a spacing that already follows the radius.
    """
    ds, dr = np.diff(distance, axis=-1), np.diff(radius, axis=-1)
    slope = dr / np.where(ds > 0, ds, 1)
    # Where the streamlines converge, the steady solution ends at slope^2 / 4
    driver = np.minimum(driver, 0.249 * slope**2)
    tau = ds / (0.5 * (radius[..., 1:] + radius[..., :-1]))
    root = np.sqrt(slope**2 - 4 * driver)
    high, low = 0.5 * (-slope + root), 0.5 * (-slope - root)
    K, factor = np.zeros(radius.shape[:-1]), np.ones(radius.shape)
    for i in range(ds.shape[-1]):  # exact for constant coefficients in a cell
        up, down, gap = high[..., i], low[..., i], root[..., i]
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.where(gap > 0, (K - up) / (K - down), 0) * np.exp(-gap * tau[..., i])
            after = np.where(gap > 0, (up - down * y) / (1 - y), K)
        factor[..., i + 1] = factor[..., i] * np.exp(0.5 * (K + after) * tau[..., i])
        K = after
    return factor


def flat_plate_film(length, p, T, M, condition, turbulent):
    """Film coefficient (kg/(m^2 s)) at a running length, given edge conditions."""
    rho_ref, mu_ref, u = reference_state(p, T, M, condition)
    re = rho_ref * u * length / mu_ref
    with np.errstate(divide="ignore", invalid="ignore"):
        half_cf = np.where(turbulent,
                           # Schultz-Grunow's law takes over from the 1/5-power law at 10 million
                           np.where(re < 1e7, 0.0296 * re**-0.2, 0.185 * np.log10(np.maximum(re, 10))**-2.584),
                           0.332 * re**-0.5)
    return half_cf * PRANDTL**(-2 / 3) * rho_ref * u


def surface_heating(s, spacing, p, T, M, condition):
    """
    Heating along streamlines that start at a leading edge.

    Parameters
    ----------
    s, spacing : array of float
        (..., m + 1) cell boundaries, as in running_length().
    p, T, M : array of float
        Pressure (Pa), temperature (K) and Mach number at the edge of the
        boundary layer, in the middle of each of the m cells.
    condition : FlightCondition
        Its transition_reynolds decides where the flow is turbulent, and
        T_wall only enters the reference temperature.

    Returns
    -------
    CH0 (kg/(m^2 s)), h_r (J/kg), turbulent (bool), each (..., m).
    """
    u = M * np.sqrt(condition.gamma * R_AIR * T)
    edge_re = p / (R_AIR * T) * u / viscosity(T) * 0.5 * (s[..., 1:] + s[..., :-1])
    turbulent = edge_re >= condition.transition_reynolds
    length = np.where(turbulent, running_length(s, spacing, TURBULENT), running_length(s, spacing, LAMINAR))
    return (flat_plate_film(length, p, T, M, condition, turbulent),
            _recovery_enthalpy(T, u, turbulent, condition), turbulent)


def _stagnation_film(p, T, gradient, T_wall):
    """The part of Fay and Riddell's formulas that a cylinder and a sphere share."""
    edge, wall = (p / (R_AIR * temperature) * viscosity(temperature) for temperature in (T, T_wall))
    return PRANDTL**-0.6 * edge**0.4 * wall**0.1 * np.sqrt(gradient)


def _swept_line_factor(wall_ratio, yaw):
    """
    Replaces Fay and Riddell's 0.57 on the stagnation line of a swept cylinder.

    A fit to numerical solutions of the swept similarity equations with
    Sutherland viscosity, for Mach 4 to 12, walls of 300 to 1500 K and sweep up
    to 80 deg: 2% standard error, 11% at worst. wall_ratio is wall over total
    temperature. yaw is total temperature over that of the flow normal to the
    cylinder.
    """
    return 0.558 * (1 + 0.133 * wall_ratio**1.17 * (yaw**0.77 - 1))


def swept_cylinder_heating(sweep, phi, radius, condition, attachment_line_limit=ATTACHMENT_LINE_LIMIT):
    """
    Heating of a long swept cylinder.

    The pressure is cylinder_pressure(). The flow normal to the cylinder must be
    supersonic, and the velocity gradient is best above a normal Mach number of 2.

    Parameters
    ----------
    sweep : array of float
        Angle in radians between the freestream and the plane normal to the cylinder.
    phi : array of float
        Angle in radians around the cylinder from the stagnation line.
    radius : array of float
        Radius (m). These three broadcast together.
    condition : FlightCondition
    attachment_line_limit : float
        Attachment-line Reynolds number for turbulent flow. The default suits
        an edge disturbed at the nose; a smooth one stays laminar to about 570.

    Returns
    -------
    dict with CH0 (kg/(m^2 s)), h_r (J/kg), p_w (Pa), turbulent (bool) and
    R_attachment, the attachment-line Reynolds number.
    """
    sweep, phi, radius = np.broadcast_arrays(sweep, np.maximum(np.abs(phi), 1e-3), radius)
    gamma, cp, T_wall = condition.gamma, _cp(condition), condition.T_wall
    speed = condition.M * np.sqrt(gamma * R_AIR * condition.T)
    M_normal, along = condition.M * np.cos(sweep), speed * np.sin(sweep)
    T_normal = condition.T * (1 + 0.5 * (gamma - 1) * M_normal**2)
    T_total = T_normal + 0.5 * along**2 / cp
    p_stagnation = condition.p * (1 + 0.5 * gamma * M_normal**2 * stagnation_pressure_coefficient(M_normal, gamma))
    floor = condition.p / p_stagnation
    # Velocity gradient at the stagnation line: NACA Report 1379, Eq. (62)
    gradient = np.sqrt(2 * R_AIR * T_normal * (1 - floor)) / radius

    def around(angle, floor=floor, T_normal=T_normal):
        """Pressure over stagnation pressure, temperature, and velocity around the cylinder."""
        ratio, _ = cylinder_pressure(angle, floor)
        T = T_normal * ratio**((gamma - 1) / gamma)
        return ratio, T, np.sqrt(2 * cp * (T_normal - T))

    ratio, T, u = around(phi)
    # Points between the stagnation line and phi, packed towards the line
    t = np.linspace(0, 1, 41)[1:]
    ratios, Ts, us = around(phi[..., None] * t**2, floor[..., None], T_normal[..., None])
    weights = 2 * t * phi[..., None] * radius[..., None] / (len(t))
    weights[..., -1] *= 0.5

    # Laminar: the stagnation-line value, times local similarity around the cylinder. The enthalpy
    # gradient grows with the pressure-gradient parameter beta (1 at the line) about as beta^0.083.
    film_line = (_swept_line_factor(T_wall / T_total, T_total / T_normal)
                 * _stagnation_film(p_stagnation, T_normal, gradient, T_wall))
    xi = np.sum(ratios * us * weights, axis=-1)
    slope = (gamma - 1) / gamma * cp * T / ratio * cylinder_pressure(phi, floor)[1] / (u * radius)
    beta = 2 * xi * slope / (ratio * u**2) * T_normal / T
    laminar = film_line * ratio * u / np.sqrt(2 * gradient * xi) * np.maximum(beta, 0.1)**0.083

    # Turbulent: the streamline spacing is proportional to u / V, and ds = V / u dx
    def spread(ratio, T, u, V):
        rho_ref, mu_ref, _ = reference_state(ratio, T, V / np.sqrt(gamma * R_AIR * T), condition)
        return rho_ref * mu_ref**0.25 * V, u / V

    V, Vs = np.hypot(along, u), np.hypot(along[..., None], us)
    flux, spacing = spread(ratio, T, u, V)
    fluxes, spacings = spread(ratios, Ts, us, Vs)
    length = np.sum(fluxes * spacings**0.25 * weights, axis=-1) / (flux * spacing**1.25)
    turbulent_film = flat_plate_film(length, ratio * p_stagnation, T, V / np.sqrt(gamma * R_AIR * T), condition, True)

    # NASA CR-189586, Eqs. (23) and (27)
    T_line = T_normal + 0.1 * (T_wall - T_normal) + 0.6 * PRANDTL**0.5 * (T_total - T_normal)
    R_attachment = along / np.sqrt(viscosity(T_line) * R_AIR * T_line / p_stagnation * gradient)
    turbulent = R_attachment > attachment_line_limit
    return {"CH0": np.where(turbulent, np.maximum(turbulent_film, laminar), laminar),
            "h_r": _recovery_enthalpy(T, V, turbulent, condition),
            "p_w": ratio * p_stagnation, "turbulent": turbulent, "R_attachment": R_attachment}


def sphere_stagnation_film(radius, condition):
    """Laminar film coefficient (kg/(m^2 s)) at the nose of a sphere (Fay and Riddell, 1958)."""
    M, gamma = condition.M, condition.gamma
    T_total = condition.T * (1 + 0.5 * (gamma - 1) * M**2)
    p_stagnation = condition.p * (1 + 0.5 * gamma * M**2 * stagnation_pressure_coefficient(M, gamma))
    gradient = np.sqrt(2 * R_AIR * T_total * (1 - condition.p / p_stagnation)) / radius
    return 0.763 * _stagnation_film(p_stagnation, T_total, gradient, condition.T_wall)


def edge_heating(surface, condition, attachment_line_limit=ATTACHMENT_LINE_LIMIT, alpha_deg=0.0):
    """
    Heating of each cell of a blunt leading edge, as a cylinder with the local sweep and radius.

    Returns swept_cylinder_heating() with the area vectors, centres, phi and radius of the cells.
    """
    area, centre, _ = _cells(surface.edge)
    area = area * -np.sign(area[..., 0].sum())
    along = np.diff(surface.edge, axis=0)
    along = 0.5 * (along[:, :-1] + along[:, 1:])
    wind = _wind(alpha_deg)
    sweep = np.arcsin(np.clip(np.abs(along @ wind) / np.linalg.norm(along, axis=-1), 0, 1))
    facing = -(area @ wind) / np.linalg.norm(area, axis=-1)
    phi = np.arccos(np.clip(facing / np.cos(sweep), 0, 1))
    radius = np.broadcast_to(0.5 * (surface.edge_radius[:-1] + surface.edge_radius[1:])[:, None], phi.shape)
    return swept_cylinder_heating(sweep, phi, radius, condition, attachment_line_limit) | {
        "area": area, "centre": centre, "phi": phi, "radius": radius}


def shear_along(CH0, speed):
    """
    Wall shear stress (Pa) along a swept cylinder, from its film coefficient and the speed along it (m/s).

    The velocity along the cylinder and the enthalpy obey the same boundary-layer
    equation at a Prandtl number of 1 (NACA Report 1379), so heating gives friction.
    """
    return CH0 * PRANDTL**0.54 * speed


def edge_friction(surface, condition, alpha_deg=0.0):
    """
    Friction load (N, N m) of the flow along a blunt leading edge, for one half of the vehicle; see _load().

    The part from the flow around the edge is left out.
    """
    edge = edge_heating(surface, condition, alpha_deg=alpha_deg)
    along = np.diff(surface.edge, axis=0)
    along = 0.5 * (along[:, :-1] + along[:, 1:])
    along = along / np.linalg.norm(along, axis=-1, keepdims=True)
    speed = condition.M * np.sqrt(condition.gamma * R_AIR * condition.T) * (along @ _wind(alpha_deg))
    shear = shear_along(edge["CH0"], speed) * np.linalg.norm(edge["area"], axis=-1)
    return _load(shear[..., None] * along, _cells(surface.edge)[1])


def heating(surface, condition, attachment_line_limit=ATTACHMENT_LINE_LIMIT, flow=None, alpha_deg=0.0):
    """
    Heating of one half of the vehicle, one row per cell.

    Parameters
    ----------
    surface : LowerSurface
        As for analyze(), in metres. Without a blunt edge there are no edge
        rows, because the heating of a sharp edge has no limit.
    condition : FlightCondition
        CH0 depends weakly on its T_wall.
    attachment_line_limit : float
        See swept_cylinder_heating().
    flow : OffDesignFlow
        Of the same waverider. Needed away from the design Mach number and at
        incidence. Without it the condition must be the design point.
    alpha_deg : float
        Angle of attack; positive raises the pressure on the lower surface.

    Returns
    -------
    pd.DataFrame
        region ("lower", "upper", "leading_edge" or "nose"), strip and cell
        (position along the span and along the flow or around the edge), x_m, y_m, z_m,
        outward normal nx, ny, nz, s_m (distance from the leading edge, or
        around the edge from its stagnation line), R_nose_m (edge radius, NaN
        on the surfaces), CH0_kg_m2_s, h_r_J_kg, p_w_Pa and bl_state.
    """
    if alpha_deg and flow is None:
        raise ValueError("incidence needs the off-design flow")
    check_design(surface, condition, flow)

    def rows(region, centre, area, s, radius, CH0, h_r, p, turbulent):
        size = np.linalg.norm(area, axis=-1)
        keep = size > 1e-12 * size.max()  # a sharp wingtip has collapsed cells
        normal = area[keep] / size[keep][:, None]
        strip, cell = np.indices(size.shape) if size.ndim == 2 else (np.zeros((2, 1), dtype=int))
        columns = {"region": region, "strip": strip[keep], "cell": cell[keep]}
        columns |= dict(zip(("x_m", "y_m", "z_m"), centre[keep].T)) | dict(zip(("nx", "ny", "nz"), normal.T))
        for name, value in (("s_m", s), ("R_nose_m", radius), ("CH0_kg_m2_s", CH0), ("h_r_J_kg", h_r), ("p_w_Pa", p)):
            columns[name] = np.broadcast_to(value, size.shape)[keep]
        columns["bl_state"] = np.where(np.broadcast_to(turbulent, size.shape)[keep], "turbulent", "laminar")
        return pd.DataFrame(columns)

    lower, upper = surface.grid, upper_grid(surface)
    tables = []
    for region, grid, outward in (("lower", lower, -1), ("upper", upper, 1)):
        area, centre, _ = _cells(grid)
        area = area * outward * np.sign(area[..., 1].sum())
        s = _distance(grid)
        if region == "lower":
            # Streamlines stay near planes through the cone axis, so they spread with the distance from it
            spacing = surface.axis_distance
            spacing = 2 / (1 / spacing[:-1] + 1 / spacing[1:])  # the mean curvature, if neighbours have other cones
            seen = surface.from_vertex(centre)
            if flow is None:
                p, T, M = lower_edge_conditions(surface, seen, condition)
            else:
                p, T, M = flow.cell_conditions(seen, condition, alpha_deg)
                if alpha_deg:
                    curvature = flow.crossflow_curvature(seen.reshape(-1, 3), condition.M, alpha_deg)
                    spacing = spacing * crossflow_spread(
                        spacing, s, curvature.reshape(M.shape) / (condition.gamma * M**2))
        else:
            if flow is None:
                p, T, M = upper_edge_conditions(surface, condition)
            else:
                p, T, M = off_design_upper_conditions(surface, condition, alpha_deg)
            spacing = np.ones_like(s) if surface.upper is None else surface.upper.spacing
            if surface.upper is not None:
                spacing = 0.5 * (spacing[:-1] + spacing[1:])
        with np.errstate(divide="ignore", invalid="ignore"):  # collapsed cells
            CH0, h_r, turbulent = surface_heating(s, spacing, p, T, M, condition)
        tables.append(rows(region, centre, area, 0.5 * (s[:, 1:] + s[:, :-1]), np.nan, CH0, h_r, p, turbulent))

    if surface.edge is not None:
        edge = edge_heating(surface, condition, attachment_line_limit, alpha_deg)
        tables.append(rows("leading_edge", edge["centre"], edge["area"], edge["radius"] * edge["phi"], edge["radius"],
                           edge["CH0"], edge["h_r"], edge["p_w"], edge["turbulent"]))

        speed = condition.M * np.sqrt(condition.gamma * R_AIR * condition.T)
        Cp = stagnation_pressure_coefficient(condition.M, condition.gamma)
        tip = surface.edge[0, np.argmin(surface.edge[0, :, 0])]
        tables.append(rows("nose", tip[None], np.array([[-1.0, 0, 0]]), 0.0, surface.edge_radius[0],
                           sphere_stagnation_film(surface.edge_radius[0], condition),
                           _cp(condition) * (condition.T - T_DATUM) + 0.5 * speed**2,
                           condition.p + Cp * condition.dynamic_pressure, False))
    return pd.concat(tables, ignore_index=True)
