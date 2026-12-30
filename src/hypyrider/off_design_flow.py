"""
Inviscid flow at the lower surface away from the design point.

The conical flow a waverider is cut from holds only at the design Mach number
and zero incidence. Elsewhere, each point is treated in its meridional plane
(the plane through the cone axis), where the surface streamline turns the
freestream by an angle

    delta = design flow angle + incidence seen in that plane

A streamline starts at the leading edge like a wedge flow and settles toward a
cone flow. The design solution fixes how far along it is:

    Cp_design = (1 - w) Cp_cone(M_design, delta) + w Cp_wedge(M_design, delta)

and the same w is then used at any other Mach number and incidence. Entropy is
set by the shock at the leading edge, which is a wedge of the leading-edge
deflection, and stays constant along the surface.

Where negative incidence makes the surface fall away from the freestream, the
pressure is that of a Prandtl-Meyer expansion.

So the design point is reproduced exactly, the cone is exact at every Mach
number, and so is the leading edge on the centreline. In between this is an
engineering estimate. It ignores the effect of crossflow on pressure, and it
does not notice when the shock detaches from the swept outer leading edge.
What that costs in lift is in hypyrider.leakage.
"""
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from hypyrider.conical_flow_analyzer import ConicalFlowAnalyzer
from hypyrider.isentropic_relations_solver import IsentropicRelationsSolver
from hypyrider.oblique_shock_solver import ObliqueShockSolver
from hypyrider.taylor_maccoll_solver import TaylorMaccollSolver


def _post_shock(M, gamma, theta_s):
    """Behind a shock at angle theta_s: conditions, p0_2 / p_inf, and entropy rise / R."""
    shock = ObliqueShockSolver(gamma).calculate_post_shock_conditions(M, theta_s)
    total = IsentropicRelationsSolver(gamma).isentropic_relations
    p02 = shock["P2_P1"] / total(shock["M2"])["Static Pressure Ratio (p/p0)"]
    return shock, p02, -np.log(p02 * total(M)["Static Pressure Ratio (p/p0)"])


def _pressure_coefficient(p_ratio, M, gamma):
    return (p_ratio - 1) / (0.5 * gamma * M**2)


def _solve_cone(M, gamma, theta_s):
    """Cone angle and surface Cp for one shock angle."""
    shock, p02, _ = _post_shock(M, gamma, theta_s)
    tm = TaylorMaccollSolver(gamma)
    _, V_r, V_theta = tm.calculate_velocity_components(shock["M2"], theta_s, shock["delta"])

    def at_surface(_, V):
        return V[1]
    at_surface.terminal = True
    flow = solve_ivp(lambda theta, V: tm.taylor_maccoll_system(theta, *V), (theta_s, 1e-6), [V_r, V_theta],
                     rtol=1e-9, atol=1e-11, events=at_surface)
    M_c = tm.calculate_Mach_from_components(flow.y[0, -1], 0.0)
    p = p02 * IsentropicRelationsSolver(gamma).isentropic_relations(M_c)["Static Pressure Ratio (p/p0)"]
    return flow.t[-1], _pressure_coefficient(p, M, gamma)


@lru_cache(maxsize=1024)
def cone_curve(M, gamma, n=80):
    """
    Pressure on sharp cones at zero incidence, from slender to the largest
    cone that keeps its shock attached.

    Returns
    -------
    tuple
        Interpolator for Cp as a function of the cone half-angle (radians), and
        the largest half-angle.
    """
    mu = np.arcsin(1 / M)
    # Slender cones have shocks very close to the Mach angle, so cluster there
    shock_angles = mu + (np.radians(80) - mu) * np.linspace(0, 1, n + 1)[1:]**3
    theta_c, Cp = np.array([_solve_cone(M, gamma, t) for t in shock_angles]).T
    end = np.argmax(theta_c) + 1  # beyond this lie the strong-shock solutions
    return PchipInterpolator(np.append(0, theta_c[:end]), np.append(0, Cp[:end])), theta_c[end - 1]


@lru_cache(maxsize=1024)
def wedge_curves(M, gamma, n=400):
    """
    Weak oblique shocks on wedges.

    Returns
    -------
    tuple
        Interpolators for Cp and for entropy rise / R as functions of the
        wedge angle (radians), and the largest angle with an attached shock.
    """
    mu = np.arcsin(1 / M)
    shock_angles = mu + (np.radians(80) - mu) * np.linspace(0, 1, n + 1)[1:]**2
    shock, _, entropy = _post_shock(M, gamma, shock_angles)
    end = np.argmax(shock["delta"]) + 1
    delta = np.append(0, shock["delta"][:end])
    return (PchipInterpolator(delta, np.append(0, _pressure_coefficient(shock["P2_P1"], M, gamma)[:end])),
            PchipInterpolator(delta, np.append(0, entropy[:end])), delta[-1])


def flat_upper_surface(M, gamma, alpha_deg):
    """
    Flow over an upper surface that lies along the freestream at zero incidence.

    Positive incidence turns the flow away from it (Prandtl-Meyer expansion),
    negative incidence turns the flow into it (oblique shock).

    Returns
    -------
    dict of float
        "p_ratio" (p / p_inf), "T_ratio" (T / T_inf) and "Mach".
    """
    turn = np.radians(alpha_deg)
    T0 = 1 + 0.5 * (gamma - 1) * M**2
    if turn >= 0:
        k = np.sqrt((gamma + 1) / (gamma - 1))

        def angle(mach):
            beta = np.sqrt(mach**2 - 1)
            return k * np.arctan(beta / k) - np.arctan(beta)

        if angle(M) + turn >= angle(1e4):
            raise ValueError(f"at Mach {M:g} the flow cannot turn by {alpha_deg:g} deg without leaving the surface")
        mach = brentq(lambda m: angle(m) - angle(M) - turn, M, 1e4)
        T_ratio = T0 / (1 + 0.5 * (gamma - 1) * mach**2)
        return {"p_ratio": T_ratio**(gamma / (gamma - 1)), "T_ratio": T_ratio, "Mach": mach}

    Cp, entropy, largest = wedge_curves(M, gamma)
    if -turn > largest:
        raise ValueError(f"at Mach {M:g} the shock on the upper surface detaches at {alpha_deg:g} deg")
    p_ratio = 1 + 0.5 * gamma * M**2 * float(Cp(-turn))
    T_ratio = (p_ratio * np.exp(entropy(-turn)))**((gamma - 1) / gamma)
    return {"p_ratio": p_ratio, "T_ratio": T_ratio, "Mach": np.sqrt(2 / (gamma - 1) * (T0 / T_ratio - 1))}


@lru_cache(maxsize=1024)
def expansion_curve(M, gamma, largest=np.radians(30), n=200):
    """
    Prandtl-Meyer expansion of the freestream over a surface that falls away from it.

    Returns
    -------
    tuple
        Interpolator for Cp as a function of the angle (radians), and the largest angle.
    """
    k = np.sqrt((gamma + 1) / (gamma - 1))
    beta = np.sqrt(M**2 - 1) * np.geomspace(1, 1e3, n)
    turned = k * np.arctan(beta / k) - np.arctan(beta)
    T_ratio = (1 + 0.5 * (gamma - 1) * M**2) / (1 + 0.5 * (gamma - 1) * (1 + beta**2))
    Cp = PchipInterpolator(turned - turned[0], _pressure_coefficient(T_ratio**(gamma / (gamma - 1)), M, gamma))
    return Cp, min(largest, turned[-1] - turned[0])


class OffDesignFlow:
    def __init__(self, M_design, gamma, theta_s):
        """
        Parameters
        ----------
        M_design : float
            Design Mach number.
        gamma : float
            Specific heat ratio.
        theta_s : float
            Design shock angle in radians.
        """
        self.M_design, self.gamma = float(M_design), gamma
        shock, p02, _ = _post_shock(self.M_design, gamma, theta_s)
        self.leading_edge_deflection = shock["delta"]

        # Everything known at the design point, against the ray angle
        self.table = table = ConicalFlowAnalyzer(M_design, gamma).tabulate_tm_shock_to_cone(theta_s)
        self.ray = table["Theta (radians)"].values
        self.deflection = self.ray + np.arctan2(table["V_theta"].values, table["V_r"].values)
        Cp_design = _pressure_coefficient(p02 * table["P/P0"].values, self.M_design, gamma)
        Cp_cone = cone_curve(self.M_design, gamma)[0](self.deflection)
        Cp_wedge = wedge_curves(self.M_design, gamma)[0](self.deflection)
        self.wedge_weight = (Cp_design - Cp_cone) / (Cp_wedge - Cp_cone)

    def edge_conditions(self, points, M, alpha_deg=0.0):
        """
        Flow at the edge of the boundary layer on the lower surface.

        Parameters
        ----------
        points : array of float
            (n, 3) points of the lower surface, design cone vertex at the origin.
        M : float
            Freestream Mach number.
        alpha_deg : float
            Angle of attack; positive raises the pressure on the lower surface.

        Returns
        -------
        dict of np.ndarray
            "Cp", "p_ratio" (p / p_inf), "T_ratio" (T / T_inf) and "Mach".

        Raises
        ------
        ValueError
            If the flow is not supersonic, or a deflection is too large for an
            attached shock or an attached expansion.
        """
        x, y, z = np.asarray(points, dtype=float).T
        M, gamma = float(M), self.gamma
        if M <= 1:
            raise ValueError(f"the freestream must be supersonic, got Mach {M:g}")

        radius = np.hypot(y, z)
        ray = np.arctan2(radius, x)
        incidence = np.arctan(np.tan(np.radians(alpha_deg)) * -y / radius)
        deflection = np.interp(ray, self.ray, self.deflection) + incidence
        at_leading_edge = self.leading_edge_deflection + incidence

        Cp_cone, largest_cone = cone_curve(M, gamma)
        Cp_wedge, entropy_wedge, largest_wedge = wedge_curves(M, gamma)
        largest = min(largest_cone, largest_wedge)
        Cp_expansion, lowest = expansion_curve(M, gamma)
        turned = np.concatenate([deflection, at_leading_edge])
        if turned.min() < -lowest or turned.max() > largest:
            raise ValueError(f"at Mach {M:g} the flow can turn by {-np.degrees(lowest):.1f} to "
                             f"{np.degrees(largest):.1f} deg, but it turns by {np.degrees(turned.min()):.1f} to "
                             f"{np.degrees(turned.max()):.1f} deg")

        w = np.interp(ray, self.ray, self.wedge_weight)
        into, away = np.maximum(deflection, 0), np.maximum(-deflection, 0)
        Cp = np.where(deflection > 0, (1 - w) * Cp_cone(into) + w * Cp_wedge(into), Cp_expansion(away))

        # Total temperature is conserved, total pressure falls by exp(-entropy / R)
        p_ratio = 1 + 0.5 * gamma * M**2 * Cp
        T0 = 1 + 0.5 * (gamma - 1) * M**2
        p0 = T0**(gamma / (gamma - 1)) * np.exp(-entropy_wedge(np.maximum(at_leading_edge, 0)))
        T0_Te = (p0 / p_ratio)**((gamma - 1) / gamma)
        return {"Cp": Cp, "p_ratio": p_ratio, "T_ratio": T0 / T0_Te,
                "Mach": np.sqrt(2 / (gamma - 1) * (T0_Te - 1))}

    def cell_conditions(self, centres, condition, alpha_deg=0.0):
        """Pressure (Pa), temperature (K) and Mach number at an array (..., 3) of points, for a FlightCondition."""
        edge = self.edge_conditions(np.reshape(centres, (-1, 3)), condition.M, alpha_deg)
        p, T, M = (edge[name].reshape(np.shape(centres)[:-1]) for name in ("p_ratio", "T_ratio", "Mach"))
        return p * condition.p, T * condition.T, M

    def crossflow_curvature(self, points, M, alpha_deg, step=np.radians(4)):
        """
        Second derivative of the pressure with the angle around the cone axis,
        over the pressure. Negative where the pressure peaks, as on the
        windward side; it drives the crossflow at incidence.
        """
        x, y, z = np.asarray(points, dtype=float).T
        before, here, after = (
            self.edge_conditions(np.column_stack([x, y * np.cos(turn) - z * np.sin(turn),
                                                  z * np.cos(turn) + y * np.sin(turn)]), M, alpha_deg)["p_ratio"]
            for turn in (-step, 0, step))
        return (before - 2 * here + after) / step**2 / here
