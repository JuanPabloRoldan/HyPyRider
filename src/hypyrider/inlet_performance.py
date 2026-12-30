"""
Whether an inlet starts, and what friction costs it.

    condition = FlightCondition.at_altitude(8, 30000)
    inlet_performance(inlet, condition)                  # with friction
    inlet_performance(inlet, condition, friction=False)  # the inviscid design

Starting. A duct that contracts too much holds a normal shock ahead of itself and never
fills with supersonic flow. Three contraction limits matter:

- Kantrowitz: flow behind a normal shock just fits through the throat. Below it, a closed
  duct starts on its own (Kantrowitz and Donaldson, NACA ACR L5D20, 1945).
- Spillage: above Kantrowitz, an inlet can still start if it can spill flow overboard, as
  one cut from a sector of a Busemann flow does. The limit is Molder's startability index
  of 0.6 (STO-EN-AVT-195-07), a rule fitted to a few cases.
- Isentropic: the throat chokes even without losses, so supersonic flow cannot exist.

Friction. A turbulent boundary layer drags on the wall, and its thickness narrows the
duct, which raises the pressure on the contracting wall. The second effect is the larger
one at high Mach number. The layer follows the momentum equation and power-law velocity
profile of Tucker, NACA TN 2337 (1951), with the skin friction of the aerodynamics
module. It is found on the design pressures, then the core flow is marched once through the
narrowed duct. Repeating that does not settle, because the exit shock then meets the wall
ahead of the corner, where boundary-layer theory fails. The exit state is the uniform one
with the same mass, momentum and energy (stream-thrust average).

Not covered: laminar flow, transition, separation, and shocks that reflect from the
boundary layer. A strong exit shock can separate the layer and unstart the inlet.
"""
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

from hypyrider.aerodynamics import _mean_shear
from hypyrider.atmosphere import R_AIR
from hypyrider.busemann_inlet import ahead_of_exit_shock
from hypyrider.duct_march import SubsonicFlowError, march_duct

SPILLAGE_INDEX = 0.6
_RECOVERY_FACTOR = 0.89  # turbulent, Prandtl number^(1/3)
_PRANDTL = 0.71
_PROFILE_N = 7  # u ~ y^(1/N)
_MAX_DISPLACEMENT = 0.6  # of the wall radius; a thicker layer leaves no core to speak of


def _mass_flux(M, gamma):
    """Mass flow per area, over p0 / sqrt(R T0)."""
    return M * np.sqrt(gamma) * (1 + (gamma - 1) / 2 * M**2) ** (-(gamma + 1) / (2 * (gamma - 1)))


def starting_limits(M, gamma=1.4):
    """
    Largest contraction ratios (entry over throat area) at a flight Mach number, by name:
    kantrowitz, spillage and isentropic. See the module's description.
    """
    if M <= 1:
        raise ValueError("M must be above 1")
    isentropic = _mass_flux(1, gamma) / _mass_flux(M, gamma)
    # With the shock normal to the flow, only the total pressure ratio is needed.
    behind = np.sqrt((1 + (gamma - 1) / 2 * M**2) / (gamma * M**2 - (gamma - 1) / 2))
    kantrowitz = isentropic * ahead_of_exit_shock(behind, np.pi / 2, gamma)[2]
    # The index is linear in throat over entry area: 1 at Kantrowitz, 0 at isentropic.
    spillage = 1 / (SPILLAGE_INDEX / kantrowitz + (1 - SPILLAGE_INDEX) / isentropic)
    return {"kantrowitz": kantrowitz, "spillage": spillage, "isentropic": isentropic}


def starting_status(contraction_ratio, M, gamma=1.4):
    """
    One of
    - "self-starts"
    - "starts with spillage": only if the inlet has openings that spill flow
    - "needs starting aid": bleed, variable geometry or overspeeding, but it can then run
    - "unstarted": the throat is too small to pass the flow at this Mach number

    Use the contraction of the closed part of the inlet. For a full Busemann inlet that is all of it.
    """
    limits = starting_limits(M, gamma)
    if contraction_ratio <= limits["kantrowitz"]:
        return "self-starts"
    if contraction_ratio <= limits["spillage"]:
        return "starts with spillage"
    return "needs starting aid" if contraction_ratio < limits["isentropic"] else "unstarted"


def _shape_factor(M, wall_ratio, gamma, recovery_factor=_RECOVERY_FACTOR):
    """
    Displacement over momentum thickness. wall_ratio is wall over edge temperature. The
    temperature follows the velocity as in the Crocco-Busemann relation.
    """
    M, wall_ratio = np.atleast_1d(M)[:, None], np.atleast_1d(wall_ratio)[:, None]
    # y = u^N turns the thickness integrals into smooth ones over u.
    nodes, weights = np.polynomial.legendre.leggauss(40)
    u, weights = (nodes + 1) / 2, weights / 2
    heating = recovery_factor * (gamma - 1) / 2 * M**2
    density = 1 / (wall_ratio + (1 + heating - wall_ratio) * u - heating * u**2)
    dy = _PROFILE_N * u ** (_PROFILE_N - 1) * weights
    return np.sum((1 - density * u) * dy, axis=1) / np.sum(density * u * (1 - u) * dy, axis=1)


def _boundary_layer(x, r, p, p0, T0, condition, adiabatic_wall):
    """Displacement thickness at each wall point, friction drag (N) and heat to the wall (W)."""
    g = condition.gamma
    M = np.sqrt(2 / (g - 1) * ((p0 / p) ** ((g - 1) / g) - 1))
    T = T0 / (1 + (g - 1) / 2 * M**2)
    U = M * np.sqrt(g * R_AIR * T)
    T_recovery = T * (1 + _RECOVERY_FACTOR * (g - 1) / 2 * M**2)
    T_wall = T_recovery if adiabatic_wall else np.full_like(T, condition.T_wall)
    H = _shape_factor(M, T_wall / T, g)

    def middle(a):
        return (a[1:] + a[:-1]) / 2

    ds = np.hypot(np.diff(x), np.diff(r))
    s = np.concatenate([[0], np.cumsum(ds)])
    shear = _mean_shear(s[:-1], s[1:], middle(p), middle(T), middle(M), replace(condition, T_wall=middle(T_wall)))

    # d(rho U^2 theta r)/ds = shear r - (rho U^2 theta r) H d(ln U)/ds
    growth = np.exp(-middle(H) * np.diff(np.log(U)))
    momentum = np.zeros_like(x)
    for k in range(len(ds)):
        momentum[k + 1] = momentum[k] * growth[k] + shear[k] * middle(r)[k] * ds[k] * np.sqrt(growth[k])
    displacement = H * momentum / (p / (R_AIR * T) * U**2 * r)

    # Reynolds analogy, with Prandtl number^(-2/3)
    cp = g * R_AIR / (g - 1)
    heat_flux = shear * _PRANDTL ** (-2 / 3) * cp * middle(T_recovery - T_wall) / middle(U)
    ring = 2 * np.pi * middle(r)
    return displacement, np.sum(shear * ring * np.diff(x)), np.sum(heat_flux * ring * ds)


def _uniform_exit(thrust, mass_flow, T0, gamma):
    """Supersonic Mach number with this stream thrust (p A + m U), mass flow and total temperature."""
    def specific_thrust(M):
        return (1 + gamma * M**2) / (M * np.sqrt(gamma * (1 + (gamma - 1) / 2 * M**2)))

    target = thrust / (mass_flow * np.sqrt(R_AIR * T0))
    # The least thrust that carries the flow is at Mach 1. Below that the duct is choked.
    if target <= specific_thrust(1):
        return None
    return brentq(lambda M: specific_thrust(M) - target, 1, 100)


def inlet_performance(inlet, condition, friction=True, adiabatic_wall=False, n_cells=60):
    """
    Exit state and starting of a Busemann inlet at its design Mach number.

    Parameters
    ----------
    inlet : BusemannInlet
        In metres: friction depends on size. The exit flow must be supersonic when friction is on.
    condition : FlightCondition
        With the inlet's Mach number and gamma. The boundary layer is turbulent from the leading
        edge, so transition_reynolds must stay 0.
    friction : bool
        False returns the inviscid design values.
    adiabatic_wall : bool
        Use an uncooled wall at its recovery temperature instead of condition.T_wall.
    n_cells : int
        Cells across the core flow.

    Returns
    -------
    dict
        starting: see starting_status(). It is "unstarted" if the model finds no supersonic flow
        through the duct once friction is on, and the exit values are then nan.
        exit_mach, total_pressure_recovery, pressure_ratio: at the exit, uniform flow.
        friction_drag, viscous_pressure_drag: N. The second is the added pressure force.
        blockage: share of the exit area taken by the boundary layer.
    """
    g = condition.gamma
    if not np.isclose(condition.M, inlet.M1) or not np.isclose(g, inlet.gamma):
        raise ValueError("the condition must have the inlet's Mach number and gamma")
    starting = starting_status(inlet.contraction_ratio, inlet.M1, g)
    if not friction:
        return {"starting": starting, "exit_mach": inlet.M_exit,
                "total_pressure_recovery": inlet.total_pressure_recovery, "pressure_ratio": inlet.pressure_ratio,
                "friction_drag": 0.0, "viscous_pressure_drag": 0.0, "blockage": 0.0}
    if inlet.M_exit <= 1:
        raise ValueError("friction needs a supersonic exit")
    if condition.transition_reynolds != 0:
        raise ValueError("only a fully turbulent boundary layer is modelled")

    x, r = inlet.contour[::-1].T
    total = 1 + (g - 1) / 2 * condition.M**2
    p0, T0 = condition.p * total ** (g / (g - 1)), condition.T * total
    area = np.pi * r**2
    mass_flow = area[0] * p0 * _mass_flux(condition.M, g) / np.sqrt(R_AIR * T0)
    thrust = area[-1] * inlet.pressure_ratio * condition.p * (1 + g * inlet.M_exit**2)
    design_pressure = inlet.flow_table["P/P0"].values[::-1] * p0

    def wall_pressure(displacement):
        steps, pressure, _, _ = march_duct(x, r - displacement, condition.M, g, n_cells=n_cells)
        return np.interp(x, steps, pressure) * p0

    layer, drag, heat = _boundary_layer(x, r, design_pressure, p0, T0, condition, adiabatic_wall)
    T0_exit = T0 - heat / (mass_flow * g * R_AIR / (g - 1))
    blockage = 1 - (1 - min(layer[-1] / r[-1], 1)) ** 2

    # Only the change from the undisplaced march is used, so its numerical error cancels.
    exit_mach = None
    pressure_drag = np.nan
    if (layer < _MAX_DISPLACEMENT * r).all():
        try:
            extra = wall_pressure(layer) - wall_pressure(0)
            pressure_drag = -np.sum((extra[1:] + extra[:-1]) / 2 * np.diff(area))
            exit_mach = _uniform_exit(thrust - drag - pressure_drag, mass_flow, T0_exit, g)
        except SubsonicFlowError:
            pass
    if exit_mach is None:
        return {"starting": "unstarted", "exit_mach": np.nan, "total_pressure_recovery": np.nan,
                "pressure_ratio": np.nan, "friction_drag": drag, "viscous_pressure_drag": pressure_drag,
                "blockage": blockage}
    recovery = mass_flow * np.sqrt(R_AIR * T0_exit) / (area[-1] * p0 * _mass_flux(exit_mach, g))
    exit_total = (1 + (g - 1) / 2 * exit_mach**2) ** (g / (g - 1))
    return {"starting": starting, "exit_mach": exit_mach, "total_pressure_recovery": recovery,
            "pressure_ratio": recovery * p0 / condition.p / exit_total,
            "friction_drag": drag, "viscous_pressure_drag": pressure_drag, "blockage": blockage}
