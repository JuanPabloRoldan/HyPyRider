import numpy as np
import pytest

from hypyrider.atmosphere import EARTH_RADIUS, G0, standard_atmosphere
from hypyrider.trajectory import entry_trajectory, integrate_entry, trajectory_from_table

RHO0, BETA = 1.75, 1 / 6700.0  # exponential atmosphere, close to NACA TR-1381 Fig. 1


def exponential(h):
    return RHO0 * np.exp(-BETA * h)


@pytest.mark.parametrize("angle_deg", [90, 30, 10])
def test_ballistic_entry_matches_allen_and_eggers(angle_deg):
    """NACA TR-1381, Eqs. (13), (15) and (17): no gravity, exponential density."""
    V_E, B, sin_E = 6000.0, 5000.0, np.sin(np.radians(angle_deg))
    h_start = 150e3
    f = integrate_entry(V_E, -angle_deg, h_start, B, density=exponential, g0=0.0)
    t = np.linspace(0, f.t[-1], 20001)
    V, gamma, h = f.sol(t)

    # The paper enters from infinity, so remove the trace of air above h_start
    drop = np.exp(-RHO0 / (2 * BETA * B * sin_E) * (np.exp(-BETA * h) - np.exp(-BETA * h_start)))
    assert np.allclose(V, V_E * drop, rtol=1e-7)
    assert np.allclose(gamma, -np.radians(angle_deg))

    decel = exponential(h) * V**2 / (2 * B)
    y1 = np.log(RHO0 / (BETA * B * sin_E)) / BETA
    assert y1 > 0
    assert np.isclose(h[decel.argmax()], y1, atol=50)  # the peak is flat, so its place is coarse
    assert np.isclose(decel.max(), BETA * V_E**2 * sin_E / (2 * np.e), rtol=1e-5)


def test_lift_turns_the_path_at_the_exact_rate():
    """Without gravity dgamma/dV = -(L/D)/V, so V = V_E exp(-(gamma - gamma_E) / (L/D)) in any atmosphere."""
    f = integrate_entry(6000.0, -20, 80e3, 5000.0, lift_to_drag=3.0, t_end=60, g0=0.0)
    V, gamma, _ = f.y
    assert gamma[-1] - gamma[0] > 0.1
    assert np.allclose(V, 6000 * np.exp(-(gamma - gamma[0]) / 3.0), rtol=1e-8)


def test_gravity_conserves_energy_and_angular_momentum_in_vacuum():
    f = integrate_entry(7000.0, 5, 80e3, 1000.0, t_end=1000, density=lambda h: 0.0)
    V, gamma, h = f.y
    r = EARTH_RADIUS + h
    energy = V**2 / 2 - G0 * EARTH_RADIUS**2 / r
    assert np.ptp(h) > 10e3
    assert np.allclose(energy, energy[0], rtol=1e-8)
    assert np.allclose(r * V * np.cos(gamma), r[0] * V[0] * np.cos(gamma[0]), rtol=1e-8)


def test_glide_has_the_aerotherm_columns_and_matching_freestream():
    traj = entry_trajectory(n_points=50, alpha_deg=2.0, V0=5000.0, flight_path_deg=-1.0, altitude0=60e3,
                            ballistic_coefficient=5000.0, lift_to_drag=3.0, V_end=2000.0, altitude_end=20e3)
    assert list(traj.columns) == ["t_s", "altitude_m", "V_m_s", "alpha_deg", "p_inf_Pa", "T_inf_K"]
    assert np.all(np.diff(traj["t_s"]) > 0)
    assert np.isfinite(traj.values).all()
    last = traj.iloc[-1]
    assert np.isclose(last["V_m_s"], 2000, atol=1e-3) or np.isclose(last["altitude_m"], 20e3, atol=1e-2)
    T, p = standard_atmosphere(last["altitude_m"])
    assert (last["T_inf_K"], last["p_inf_Pa"]) == (T, p)


def test_table_times_must_increase():
    with pytest.raises(ValueError):
        trajectory_from_table([0, 1, 1], [30e3] * 3, [3000.0] * 3)
