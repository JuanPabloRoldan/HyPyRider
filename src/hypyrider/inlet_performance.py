"""
Whether an inlet starts, and what friction costs it.

    condition = FlightCondition.at_altitude(8, 30000)
    inlet_performance(inlet, condition)                  # with friction
    inlet_performance(inlet, condition, friction=False)  # the inviscid design
    inlet_performance(inlet, condition, truncation_deg=4)  # with the front cut off

Starting. A duct that contracts too much holds a normal shock ahead of itself and never
fills with supersonic flow. Three contraction limits matter:

- Kantrowitz: flow behind a normal shock just fits through the throat. Below it, a closed
  duct starts on its own (Kantrowitz and Donaldson, NACA ACR L5D20, 1945).
- Spillage: above Kantrowitz, an inlet can still start if it can spill flow overboard, as
  one cut from a sector of a Busemann flow does. The limit is Molder's startability index
  of 0.6 (STO-EN-AVT-195-07), a rule fitted to a few cases.
- Isentropic: the throat chokes even without losses, so supersonic flow cannot exist.

Friction. The boundary layer drags on the wall, and its thickness narrows the duct, which
raises the pressure on the contracting wall. The second effect is the larger one at high
Mach number. The layer follows the momentum equation and power-law velocity profile of
Tucker, NACA TN 2337 (1951), or the Blasius profile where it is laminar, with the skin
friction and transition Reynolds number of the aerodynamics module. It is found on the
inviscid pressures, then the core flow is marched once through the narrowed duct. Repeating
that does not settle, because the exit shock then meets the wall ahead of the corner, where
boundary-layer theory fails. The exit state is the uniform one with the same mass, momentum
and energy (stream-thrust average).

Separation is flagged, not modelled. The pressure rise that separates a turbulent layer is
Eq. (6) of Love, NACA TN 3601 (1955). It is compared with the exit shock alone, which is all
the wall sees if the shock lands exactly on the corner, and with that shock plus its
reflection, which is what the wall sees if it lands anywhere else. A laminar layer is taken
to separate once the edge Mach number has dropped to 0.898 of its starting value (same
report, Eq. (2)), which it calls an upper limit.

What a method this fast cannot give, and how large it can be:

- The size of a separated region and the losses in it. Even Navier-Stokes with a standard
  turbulence model overpredicted the extent by about 100% in a Mach 11.3 corner flow
  (Brown, NASA/TM-2014-218353, section 2.2.3).
- Where transition happens. It is an input. Correlations fitted to one vehicle, the Shuttle
  Orbiter, leave about 2 either way in flight Mach number (Campbell et al., AIAA 2010-0247).
- The two-way coupling between the exit shock and the boundary layer. For the Mach 8 inlet
  of Ogawa et al. (2013) the recovery here is 0.47 against 0.43 from Navier-Stokes.
- Inlets that are not round, such as one cut from a sector of this flow. Their shocks and
  corner flows are three-dimensional.

Shortening the inlet lowers its contraction by far less than starting on its own would need.
"""
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

from hypyrider.aerodynamics import _mean_shear, viscosity
from hypyrider.atmosphere import R_AIR
from hypyrider.busemann_inlet import ahead_of_exit_shock, shortened_wall
from hypyrider.duct_march import SubsonicFlowError, march_duct
from hypyrider.oblique_shock_solver import ObliqueShockSolver

SPILLAGE_INDEX = 0.6
_RECOVERY_FACTOR = 0.89  # turbulent, Prandtl number^(1/3)
_PRANDTL = 0.71
_PROFILE_N = 7  # u ~ y^(1/N)
_LAMINAR_RECOVERY_FACTOR = 0.84  # Prandtl number^(1/2)
_BLASIUS_SHAPE_FACTOR = 2.591
_LAMINAR_SEPARATION = 0.898  # edge Mach number over its starting value
_SMEARING = 0.03  # pressure error that marks the numerical width of the exit shock
_CORNER_REGION = 1.0  # in exit radii: only look for it here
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


def _laminar_shape_factor(M, wall_ratio, gamma):
    """
    Blasius flow in density-weighted distance from the wall, with the Crocco-Busemann
    temperature. Both thickness integrals then reduce to the incompressible ones. Against the
    exact flat plate this is up to 9% low, at Mach 8 on an uncooled wall.
    """
    return _BLASIUS_SHAPE_FACTOR * wall_ratio + _LAMINAR_RECOVERY_FACTOR * (gamma - 1) / 2 * M**2


def separation_pressure_ratio(M, gamma=1.4):
    """Pressure rise that a turbulent boundary layer can take at this edge Mach number, p2 / p1."""
    return 1 + gamma / 2 * M**2 * 3.2 / (8 + (M - 1) ** 2)


def exit_shock_pressure_ratios(inlet):
    """
    Pressure rise through the exit shock, and through it and its reflection from a wall that
    still slopes inward. The second is infinite if the flow cannot make that turn.
    """
    g = inlet.gamma
    solver = ObliqueShockSolver(g)
    M, turn, _ = ahead_of_exit_shock(inlet.M_exit, inlet.shock_angle, g)
    single = solver.calculate_post_shock_conditions(M, inlet.shock_angle + turn)["P2_P1"]
    if inlet.M_exit <= 1:
        return single, np.inf
    angles = np.linspace(np.arcsin(1 / inlet.M_exit) + 1e-9, np.pi / 2 - 1e-9, 2000)
    turns = solver.calculate_flow_deflection_angle(inlet.M_exit, angles)
    strongest = np.argmax(turns)
    if turn > turns[strongest]:
        return single, np.inf
    weak = np.interp(turn, turns[: strongest + 1], angles[: strongest + 1])
    return single, single * solver.calculate_post_shock_conditions(inlet.M_exit, weak)["P2_P1"]


def _separation_risk(inlet):
    M = ahead_of_exit_shock(inlet.M_exit, inlet.shock_angle, inlet.gamma)[0]
    limit = separation_pressure_ratio(M, inlet.gamma)
    single, reflected = exit_shock_pressure_ratios(inlet)
    if reflected <= limit:
        return "unlikely"
    return "possible" if single <= limit else "likely"


def _boundary_layer(x, r, p, p0, T0, condition, adiabatic_wall):
    """
    Displacement thickness at each wall point, friction drag (N), heat to the wall (W) and
    whether a laminar stretch of the layer separates.
    """
    g = condition.gamma
    M = np.sqrt(2 / (g - 1) * ((p0 / p) ** ((g - 1) / g) - 1))
    T = T0 / (1 + (g - 1) / 2 * M**2)
    U = M * np.sqrt(g * R_AIR * T)

    ds = np.hypot(np.diff(x), np.diff(r))
    s = np.concatenate([[0], np.cumsum(ds)])
    laminar = p / (R_AIR * T) * U / viscosity(T) * s < condition.transition_reynolds
    # Once turbulent, the layer stays so.
    laminar = np.logical_and.accumulate(laminar)
    recovery_factor = np.where(laminar, _LAMINAR_RECOVERY_FACTOR, _RECOVERY_FACTOR)
    T_recovery = T * (1 + recovery_factor * (g - 1) / 2 * M**2)
    T_wall = T_recovery if adiabatic_wall else np.full_like(T, condition.T_wall)
    H = np.where(laminar, _laminar_shape_factor(M, T_wall / T, g), _shape_factor(M, T_wall / T, g))
    separates = bool(np.any(laminar & (M < _LAMINAR_SEPARATION * M[0])))

    def middle(a):
        return (a[1:] + a[:-1]) / 2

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
    return displacement, np.sum(shear * ring * np.diff(x)), np.sum(heat_flux * ring * ds), separates


def _uniform_exit(thrust, mass_flow, T0, gamma):
    """Supersonic Mach number with this stream thrust (p A + m U), mass flow and total temperature."""
    def specific_thrust(M):
        return (1 + gamma * M**2) / (M * np.sqrt(gamma * (1 + (gamma - 1) / 2 * M**2)))

    target = thrust / (mass_flow * np.sqrt(R_AIR * T0))
    # The least thrust that carries the flow is at Mach 1. Below that the duct is choked.
    if target <= specific_thrust(1):
        return None
    return brentq(lambda M: specific_thrust(M) - target, 1, 100)


def inlet_performance(inlet, condition, friction=True, adiabatic_wall=False, truncation_deg=0, n_cells=60):
    """
    Exit state and starting of a Busemann inlet at its design Mach number.

    Parameters
    ----------
    inlet : BusemannInlet
        In metres: friction depends on size. The exit flow must be supersonic unless
        friction is off and the inlet is full length.
    condition : FlightCondition
        With the inlet's Mach number and gamma. Its transition_reynolds sets where the
        boundary layer turns turbulent; the default is at the leading edge.
    friction : bool
        False gives inviscid values.
    adiabatic_wall : bool
        Use an uncooled wall at its recovery temperature instead of condition.T_wall.
    truncation_deg : float
        Shortens the inlet from the front: see shortened_wall().
    n_cells : int
        Cells across the core flow.

    Returns
    -------
    dict
        starting: see starting_status(). It is "unstarted" if the model finds no supersonic flow
        through the duct, and the exit values are then nan.
        separation: "unlikely", "possible" or "likely" at the exit shock, or "likely" if a
        laminar boundary layer separates in the compression. "not checked" without friction.
        exit_mach, total_pressure_recovery, pressure_ratio: at the exit, uniform flow.
        contraction_ratio, length: of the wall used.
        friction_drag, viscous_pressure_drag: N. The second is the added pressure force.
        blockage: share of the exit area taken by the boundary layer.
    """
    g = condition.gamma
    if not np.isclose(condition.M, inlet.M1) or not np.isclose(g, inlet.gamma):
        raise ValueError("the condition must have the inlet's Mach number and gamma")
    if inlet.M_exit <= 1 and (friction or truncation_deg):
        raise ValueError("friction and truncation need a supersonic exit")

    x, r = shortened_wall(inlet, truncation_deg)[::-1].T if truncation_deg else inlet.contour[::-1].T
    contraction = (r[0] / r[-1]) ** 2
    result = {"starting": starting_status(contraction, inlet.M1, g),
              "separation": _separation_risk(inlet) if friction else "not checked",
              "exit_mach": inlet.M_exit, "total_pressure_recovery": inlet.total_pressure_recovery,
              "pressure_ratio": inlet.pressure_ratio, "contraction_ratio": contraction, "length": x[-1] - x[0],
              "friction_drag": 0.0, "viscous_pressure_drag": 0.0, "blockage": 0.0}
    if not friction and not truncation_deg:
        return result

    total = 1 + (g - 1) / 2 * condition.M**2
    p0, T0 = condition.p * total ** (g / (g - 1)), condition.T * total
    area = np.pi * r**2
    mass_flow = area[0] * p0 * _mass_flux(condition.M, g) / np.sqrt(R_AIR * T0)

    def wall_pressure(wall_x, wall_r):
        steps, pressure, _, _ = march_duct(wall_x, wall_r, condition.M, g, n_cells=n_cells)
        return np.interp(x, steps, pressure) * p0

    def push(pressure):
        """Axial force on the flow from the contracting wall, against the flow."""
        return -np.sum((pressure[1:] + pressure[:-1]) / 2 * np.diff(area))

    # The design flow is known exactly. Marches are only used for differences from it, so
    # most of their numerical error cancels.
    design_x, design_r = inlet.contour[::-1].T
    pressure = np.interp(x, design_x, inlet.flow_table["P/P0"].values[::-1]) * p0
    T0_exit = T0
    unstarted = result | {"starting": "unstarted", "exit_mach": np.nan, "total_pressure_recovery": np.nan,
                          "pressure_ratio": np.nan}
    try:
        clean = wall_pressure(x, r)
        if truncation_deg:
            full = wall_pressure(design_x, design_r)
            # The march smears the exit shock onto the wall just ahead of the corner, by a
            # different amount for each shape. Hold the last ratio from before that.
            smeared = np.cumsum(abs(full / pressure - 1) > _SMEARING) * (x > x[-1] - _CORNER_REGION * r[-1]) > 0
            ratio = np.interp(x, x[~smeared], (clean / full)[~smeared])
            pressure = pressure * ratio
            thrust = area[0] * condition.p * (1 + g * condition.M**2) - push(pressure)
        else:
            thrust = area[-1] * inlet.pressure_ratio * condition.p * (1 + g * inlet.M_exit**2)
        if friction:
            layer, drag, heat, separates = _boundary_layer(x, r, pressure, p0, T0, condition, adiabatic_wall)
            viscous = {"friction_drag": drag, "blockage": 1 - (1 - min(layer[-1] / r[-1], 1)) ** 2}
            if separates:
                viscous["separation"] = "likely"
            result |= viscous
            unstarted |= viscous | {"viscous_pressure_drag": np.nan}
            if (layer > _MAX_DISPLACEMENT * r).any():
                return unstarted
            T0_exit = T0 - heat / (mass_flow * g * R_AIR / (g - 1))
            result["viscous_pressure_drag"] = push(wall_pressure(x, r - layer) - clean)
            thrust -= drag + result["viscous_pressure_drag"]
    except SubsonicFlowError:
        return unstarted

    exit_mach = _uniform_exit(thrust, mass_flow, T0_exit, g)
    if exit_mach is None:
        return unstarted
    recovery = mass_flow * np.sqrt(R_AIR * T0_exit) / (area[-1] * p0 * _mass_flux(exit_mach, g))
    exit_total = (1 + (g - 1) / 2 * exit_mach**2) ** (g / (g - 1))
    return result | {"exit_mach": exit_mach, "total_pressure_recovery": recovery,
                     "pressure_ratio": recovery * p0 / condition.p / exit_total}
