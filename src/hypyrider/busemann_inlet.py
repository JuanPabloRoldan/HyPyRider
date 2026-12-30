"""
Busemann inlet: an axisymmetric duct that slows a uniform supersonic stream to a
uniform, slower one through isentropic conical compression and one conical shock.

    inlet = design_busemann_inlet(M1=5.8, M_exit=3)
    inlet.contour, inlet.total_pressure_recovery, inlet.contraction_ratio

The flow is conical, so it obeys the same Taylor-Maccoll equation as the flow on a
cone. It is integrated upstream from the shock until the flow is parallel to the
axis, as in NASA/TM-20240008586 section 10.2. Any starting velocity other than the
one just ahead of the shock gives a flow that is not a Busemann flow.

Coordinates: x is the axis, pointing downstream, with the origin where the waves
focus. The ray angle theta is measured from +x, so it runs from the shock angle at
the exit to pi - arcsin(1/M1) at the leading edge. The wall can be any size: lengths
are in the unit of the exit radius.

This is the inviscid design flow. inlet_performance adds friction and checks whether the
inlet starts.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from hypyrider.isentropic_relations_solver import IsentropicRelationsSolver
from hypyrider.taylor_maccoll_solver import TaylorMaccollSolver

_M_MAX = 100  # integration stops here; a design this fast is outside the perfect-gas model anyway
_AXIAL = 1e-8  # radial velocity, as a fraction of the limiting speed, that counts as axial flow


@dataclass
class BusemannInlet:
    """
    The flow table has the columns of ConicalFlowAnalyzer's, from the shock's upstream
    side to the leading edge. The contour has the wall's x and r at the same rays, so
    it runs upstream. Ratios are exit over freestream, except the contraction ratio.
    """
    M1: float
    M_exit: float
    gamma: float
    shock_angle: float  # radians, from the axis
    flow_table: pd.DataFrame
    contour: np.ndarray  # (n, 2)
    total_pressure_recovery: float
    pressure_ratio: float

    @property
    def contraction_ratio(self):
        """Leading-edge area over exit area."""
        return (self.contour[-1, 1] / self.contour[0, 1]) ** 2

    @property
    def length(self):
        """Leading edge to the corner where the shock meets the wall."""
        return self.contour[0, 0] - self.contour[-1, 0]


def shortened_wall(inlet, truncation_deg):
    """
    The wall with its front cut off, as (n, 2) points running upstream like the contour.

    The cut is where the ray from the focus has turned truncation_deg from the leading edge.
    The new leading edge faces the flow at an angle, so it makes a shock that the design flow
    does not have. inlet_performance(truncation_deg=...) accounts for that.
    """
    theta = inlet.flow_table["Theta (radians)"].values
    cut = theta[-1] - np.radians(truncation_deg)
    if not theta[0] < cut <= theta[-1]:
        raise ValueError("the cut must leave some of the wall")
    r = inlet.contour[:, 1]
    kept = theta < cut - 1e-9
    # Points on one ray: interpolate the radius, then x follows.
    r_cut = np.interp(cut, theta, r)
    return np.vstack([inlet.contour[kept], [r_cut / np.tan(cut), r_cut]])


def ahead_of_exit_shock(M_exit, shock_angle, gamma=1.4):
    """
    Flow just upstream of a conical shock that leaves uniform axial flow behind it.

    Parameters
    ----------
    M_exit : float
        Mach number behind the shock. Below 1, the shock is a strong one.
    shock_angle : float
        Angle between the shock and the axis, radians.

    Returns
    -------
    tuple
        Mach number, flow angle toward the axis (radians), and the shock's total
        pressure ratio.
    """
    g = gamma
    exit_normal_sq = (M_exit * np.sin(shock_angle)) ** 2
    # The normal-shock Mach number relation is its own inverse.
    normal_sq = (1 + (g - 1) / 2 * exit_normal_sq) / (g * exit_normal_sq - (g - 1) / 2)
    density_ratio = (g + 1) * normal_sq / ((g - 1) * normal_sq + 2)
    pressure_ratio = 1 + 2 * g / (g + 1) * (normal_sq - 1)
    # The velocity along the shock is unchanged, so tan(angle to shock) scales with density.
    angle_to_shock = np.arctan(density_ratio * np.tan(shock_angle))
    recovery = density_ratio ** (g / (g - 1)) * pressure_ratio ** (-1 / (g - 1))
    return np.sqrt(normal_sq) / np.sin(angle_to_shock), angle_to_shock - shock_angle, recovery


def _integrate_upstream(M_exit, shock_angle, gamma):
    """
    Integrates from the shock to where the flow is axial. Returns the solve_ivp result
    with state (theta, V_r, V_theta), or None if the Mach number passes _M_MAX.

    At the leading edge the flow is axial and V_theta is sonic. The Taylor-Maccoll
    equation is 0/0 there, so theta is not a usable independent variable. Scaling
    every rate by (V_theta^2 - a^2) removes the singularity.
    """
    solver = TaylorMaccollSolver(gamma)
    M, turn, _ = ahead_of_exit_shock(M_exit, shock_angle, gamma)
    if M >= _M_MAX:
        return None
    _, V_r, V_theta = solver.calculate_velocity_components(M, shock_angle, -turn)

    def supersonic_margin(_, state):
        _, v_r, v_t = state
        return v_t**2 - (gamma - 1) / 2 * (1 - v_r**2 - v_t**2)

    def rates(s, state):
        return supersonic_margin(s, state) * np.array([1, *solver.taylor_maccoll_system(*state)])

    def axial(_, state):
        theta, v_r, v_t = state
        return v_r * np.sin(theta) + v_t * np.cos(theta) + _AXIAL

    def too_fast(_, state):
        return 1 - state[1] ** 2 - state[2] ** 2 - 1 / (1 + (gamma - 1) / 2 * _M_MAX**2)

    axial.terminal = too_fast.terminal = True
    result = solve_ivp(rates, (0, 1e5), [shock_angle, V_r, V_theta], method="DOP853",
                       events=[axial, too_fast], dense_output=True, rtol=1e-10, atol=1e-12)
    if len(result.t_events[1]):
        return None
    if not len(result.t_events[0]):
        raise RuntimeError(f"no axial inflow found: exit Mach {M_exit}, shock {np.degrees(shock_angle):.3f} deg")
    return result


def _inflow_mach(M_exit, shock_angle, gamma):
    flow = _integrate_upstream(M_exit, shock_angle, gamma)
    return np.inf if flow is None else TaylorMaccollSolver(gamma).calculate_Mach_from_components(*flow.y[1:, -1])


def _find_shock_angle(M1, M_exit, gamma):
    """The inflow Mach number falls steadily as the shock angle grows, so there is one root."""
    # Weakest shock: a Mach wave for supersonic exit flow, a normal shock for subsonic.
    # Strongest: the exit normal Mach number of an infinitely strong shock.
    weakest = np.arcsin(min(1, 1 / M_exit))
    strongest = np.arcsin(np.sqrt((gamma - 1) / (2 * gamma)) / M_exit) * (1 + 1e-6)

    # The isentropic compression vanishes there, so the inflow is the flow at the shock.
    lowest_inflow = ahead_of_exit_shock(M_exit, weakest, gamma)[0]
    if M1 <= lowest_inflow:
        raise ValueError(f"exit Mach {M_exit} needs an inflow above Mach {lowest_inflow:.3f}")

    def error(angle):
        inflow = lowest_inflow if angle == weakest else _inflow_mach(M_exit, angle, gamma)
        return 1 / inflow - 1 / M1

    return brentq(error, strongest, weakest, xtol=1e-13)


def design_busemann_inlet(M1, M_exit, gamma=1.4, exit_radius=1.0, n_points=200):
    """
    Finds the Busemann flow between two Mach numbers and its wall.

    Parameters
    ----------
    M1 : float
        Freestream Mach number, up to 50.
    M_exit : float
        Mach number behind the exit shock, below M1. Subsonic values use the strong shock.
    gamma : float
        Specific heat ratio.
    exit_radius : float
        Wall radius where the shock meets it. Sets the unit of length.
    n_points : int
        Points along the wall, spaced about evenly in x.

    Returns
    -------
    BusemannInlet

    Raises
    ------
    ValueError
        If no Busemann flow joins the two Mach numbers.
    """
    if not 1 < M1 <= 50:
        raise ValueError("M1 must be above 1 and at most 50")
    if not np.sqrt((gamma - 1) / (2 * gamma)) < M_exit < M1:
        raise ValueError("M_exit must be below M1 and reachable through a shock")

    shock_angle = _find_shock_angle(M1, M_exit, gamma)
    flow = _integrate_upstream(M_exit, shock_angle, gamma)
    recovery = ahead_of_exit_shock(M_exit, shock_angle, gamma)[2]

    # cot(theta) is x/r, and r varies slowly where the inlet is long.
    s = np.linspace(0, flow.t[-1], 20 * n_points)
    cot = 1 / np.tan(flow.sol(s)[0])
    s = np.interp(np.linspace(cot[0], cot[-1], n_points), cot[::-1], s[::-1])
    theta, V_r, V_theta = flow.sol(s)

    mach = TaylorMaccollSolver(gamma).calculate_Mach_from_components(V_r, V_theta)
    isentropic = IsentropicRelationsSolver(gamma).isentropic_relations
    ratios = isentropic(mach)
    density = ratios["Static Density Ratio (rho/rho0)"]
    flow_table = pd.DataFrame({
        "Theta (radians)": theta, "Mach": mach, "V_r": V_r, "V_theta": V_theta,
        "P/P0": ratios["Static Pressure Ratio (p/p0)"], "T/T0": ratios["Static Temperature Ratio (T/T0)"],
        "rho/rho0": density,
    })

    # All the flow inside the wall crosses every ray cone, so r^2 rho V_theta / sin(theta) is constant.
    radius = np.sqrt(-np.sin(theta) / (density * V_theta))
    radius *= exit_radius / radius[0]

    pressure = "Static Pressure Ratio (p/p0)"
    return BusemannInlet(
        M1=M1, M_exit=M_exit, gamma=gamma, shock_angle=shock_angle, flow_table=flow_table,
        contour=np.column_stack([radius / np.tan(theta), radius]),
        total_pressure_recovery=recovery,
        pressure_ratio=recovery * isentropic(M_exit)[pressure] / isentropic(M1)[pressure],
    )
