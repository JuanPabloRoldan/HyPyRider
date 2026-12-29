"""
Flight history: altitude, speed and angle of attack against time, with the
freestream pressure and temperature that go with them.

Every trajectory is a DataFrame with the columns of the aerotherm
trajectory.csv: t_s, altitude_m, V_m_s, alpha_deg, p_inf_Pa, T_inf_K. SI units.
"""
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from velocity_altitude_map import EARTH_RADIUS, G0, KELVIN_OFFSET, calculate_density, standard_atmosphere


def trajectory_from_table(t_s, altitude_m, V_m_s, alpha_deg=0.0):
    """
    Trajectory from a known history, e.g. flight data or another code.

    Parameters
    ----------
    t_s : array of float
        Strictly increasing times.
    altitude_m : array of float
        Geometric altitude, up to 86 km.
    V_m_s : array of float
        Speed relative to the air.
    alpha_deg : float or array of float
        Angle of attack.

    Returns
    -------
    pd.DataFrame
    """
    t_s = np.asarray(t_s, dtype=float)
    if np.any(np.diff(t_s) <= 0):
        raise ValueError("times must be strictly increasing")
    T, p = np.array([standard_atmosphere(h) for h in altitude_m]).T
    return pd.DataFrame({"t_s": t_s, "altitude_m": altitude_m, "V_m_s": V_m_s,
                         "alpha_deg": alpha_deg, "p_inf_Pa": p, "T_inf_K": T})


def standard_density(altitude):
    """Density (kg/m^3) of the 1976 standard atmosphere at a geometric altitude (m)."""
    T, p = standard_atmosphere(altitude)
    return calculate_density(p, T - KELVIN_OFFSET)


def integrate_entry(V0, flight_path_deg, altitude0, ballistic_coefficient, lift_to_drag=0.0,
                    t_end=5000.0, altitude_end=0.0, V_end=0.0, density=standard_density, g0=G0):
    """
    Integrates planar, unpowered flight over a round, non-rotating Earth.

        dV/dt     = -rho V^2 / (2 B) - g sin(gamma)
        dgamma/dt =  rho V (L/D) / (2 B) - (g/V - V/r) cos(gamma)
        dh/dt     =  V sin(gamma)

    Parameters
    ----------
    V0 : float
        Entry speed (m/s).
    flight_path_deg : float
        Entry flight-path angle, negative when descending.
    altitude0 : float
        Entry altitude (m).
    ballistic_coefficient : float
        B = m / (C_D A) in kg/m^2, constant.
    lift_to_drag : float
        L/D, constant. Zero gives ballistic entry.
    t_end, altitude_end, V_end : float
        Stop at the first of these to be reached.
    density : callable
        Density (kg/m^3) as a function of altitude (m).
    g0 : float
        Gravity at zero altitude (m/s^2).

    Returns
    -------
    scipy OdeResult
        y holds V (m/s), flight-path angle (rad) and altitude (m). sol(t)
        interpolates between steps.
    """
    def rates(t, state):
        V, gamma, h = state
        r = EARTH_RADIUS + h
        g = g0 * (EARTH_RADIUS / r)**2
        # Curvature of the Earth only matters together with gravity
        turn = (g / V - V / r) if g0 else 0.0
        drag = density(h) * V**2 / (2 * ballistic_coefficient)
        return [-drag - g * np.sin(gamma),
                drag * lift_to_drag / V - turn * np.cos(gamma),
                V * np.sin(gamma)]

    events = [lambda t, s: s[2] - altitude_end, lambda t, s: s[0] - V_end]
    for event in events:
        event.terminal, event.direction = True, -1
    return solve_ivp(rates, (0, t_end), [V0, np.radians(flight_path_deg), altitude0],
                     method="DOP853", rtol=1e-10, atol=1e-8, events=events, dense_output=True)


def entry_trajectory(n_points=200, alpha_deg=0.0, **entry):
    """
    Trajectory of an unpowered entry or glide in the 1976 standard atmosphere.

    Parameters
    ----------
    n_points : int
        Evenly spaced times to return.
    alpha_deg : float
        Constant angle of attack.
    **entry
        Passed to integrate_entry().

    Returns
    -------
    pd.DataFrame
    """
    flight = integrate_entry(**entry)
    if flight.status < 0:
        raise RuntimeError(flight.message)
    t = np.linspace(0, flight.t[-1], n_points)
    V, _, h = flight.sol(t)
    return trajectory_from_table(t, h, V, alpha_deg)
