"""
Published values, each read from the document itself:

Kantrowitz and Donaldson, NACA ACR L5D20 (1945), ntrs.nasa.gov/citations/19930093667, figure 3.
Molder, STO-EN-AVT-195-07, sections 3 and 4.
Tucker, NACA TN 2337 (1951), ntrs.nasa.gov/citations/19930082973, table VII.
Ogawa, Molder and Boyce, J. Fluid Sci. Tech. 8 (2013) 186: Navier-Stokes solution of a full Mach 8
    Busemann inlet. Contraction 11.2, exit radius 0.1 m, 1197 Pa, 226.5 K, turbulent, adiabatic wall.
    Recovery is 0.97 without friction and 0.43 with it.

One case disagrees: Molder's simulation started at Mach 3 with throat over entry area 0.510, although
the 0.526 limit in the same paper says it should not. starting_status() says it needs a starting aid.
"""
import numpy as np
import pytest
from scipy.optimize import brentq

from hypyrider.aerodynamics import FlightCondition
from hypyrider.busemann_inlet import design_busemann_inlet
from hypyrider.inlet_performance import (
    _mass_flux,
    _shape_factor,
    _uniform_exit,
    inlet_performance,
    starting_limits,
    starting_status,
)


@pytest.mark.parametrize("contraction, fails, runs", [
    (1.095, 1.45, 1.54), (1.14, 1.66, 1.70), (1.185, 1.82, 1.90), (1.30, 2.33, 2.48)])
def test_kantrowitz_matches_nacas_wind_tunnel(contraction, fails, runs):
    """Diffusers of fixed contraction started between these Mach numbers, read off figure 3 with 0.02 to spare."""
    starts = brentq(lambda M: starting_limits(M)["kantrowitz"] - contraction, 1.01, 4)
    assert fails < starts < runs


def test_spillage_limit_matches_molder():
    assert 1 / starting_limits(3)["spillage"] == pytest.approx(0.526, abs=5e-4)


def test_starting_status():
    assert starting_status(1.3, 3) == "self-starts"
    assert starting_status(1.6, 3) == "starts with spillage"
    assert starting_status(1 / 0.398, 3) == "needs starting aid"  # stayed unstarted, Molder section 4
    assert starting_status(10, 8.33) == "needs starting aid"  # started only impulsively in Molder's gun tunnel
    assert starting_status(4.3, 3) == "unstarted"
    with pytest.raises(ValueError):
        starting_limits(0.8)


@pytest.mark.parametrize("M, H", [(1, 1.73364), (4, 8.3646), (5, 12.3079), (8, 29.2975), (10, 44.9212)])
def test_shape_factor_matches_tucker(M, H):
    """His tables assume a constant total temperature: recovery factor 1 and an adiabatic wall."""
    assert _shape_factor(M, 1 + 0.2 * M**2, 1.4, recovery_factor=1)[0] == pytest.approx(H, rel=3e-4)


def test_exit_state_matches_fanno_flow():
    """Friction taken off the stream thrust in a straight duct, against the closed-form 4 f L / D."""
    g, M, friction = 1.4, 3.0, 0.0
    while M > 2:
        thrust = 1 + g * M**2  # over p A
        T0 = 1.0
        mass_flow = g * M / np.sqrt(g * 287.05287 / (1 + 0.2 * M**2))  # over p A
        step = 1e-3  # 4 f dx / D
        M = _uniform_exit(thrust - step * g * M**2 / 2, mass_flow, T0, g)
        friction += step

    def fanno(M):
        return (1 - M**2) / (g * M**2) + (g + 1) / (2 * g) * np.log((g + 1) * M**2 / (2 + (g - 1) * M**2))

    assert friction == pytest.approx(fanno(3) - fanno(M), rel=5e-3)


@pytest.fixture(scope="module")
def ogawa_inlet():
    M_exit = brentq(lambda M: design_busemann_inlet(8, M).contraction_ratio - 11.2, 4, 5, xtol=1e-3)
    return design_busemann_inlet(8, M_exit, exit_radius=0.1)


def test_mach_8_inlet_against_navier_stokes(ogawa_inlet):
    condition = FlightCondition(M=8, p=1197, T=226.5)
    without = inlet_performance(ogawa_inlet, condition, friction=False)
    assert without["total_pressure_recovery"] == pytest.approx(0.97, abs=0.012)
    assert without["friction_drag"] == 0

    result = inlet_performance(ogawa_inlet, condition, adiabatic_wall=True)
    assert result["total_pressure_recovery"] == pytest.approx(0.43, abs=0.045)  # ours is 0.467
    assert result["starting"] == "needs starting aid"
    # One-dimensional continuity ties the recovery to the exit Mach number.
    assert result["total_pressure_recovery"] == pytest.approx(
        ogawa_inlet.contraction_ratio * _mass_flux(8, 1.4) / _mass_flux(result["exit_mach"], 1.4), rel=1e-3)


def test_grid_and_size():
    condition = FlightCondition.at_altitude(6, 25000)
    small = design_busemann_inlet(6, 3, exit_radius=0.1)
    coarse, fine = (inlet_performance(small, condition, n_cells=n)["total_pressure_recovery"] for n in (40, 100))
    assert coarse == pytest.approx(fine, abs=0.01)
    large = design_busemann_inlet(6, 3, exit_radius=1)
    assert coarse < inlet_performance(large, condition)["total_pressure_recovery"] < large.total_pressure_recovery


def test_friction_can_unstart_an_inlet():
    inlet = design_busemann_inlet(4, 1.5, exit_radius=0.15)
    condition = FlightCondition.at_altitude(4, 20000)
    assert inlet_performance(inlet, condition, friction=False)["starting"] == "needs starting aid"
    result = inlet_performance(inlet, condition)
    assert result["starting"] == "unstarted"
    assert np.isnan(result["exit_mach"])


def test_unsupported_inputs():
    inlet = design_busemann_inlet(6, 3)
    with pytest.raises(ValueError, match="Mach number"):
        inlet_performance(inlet, FlightCondition.at_altitude(5, 25000))
    with pytest.raises(ValueError, match="turbulent"):
        inlet_performance(inlet, FlightCondition.at_altitude(6, 25000, transition_reynolds=1e6))
    with pytest.raises(ValueError, match="supersonic exit"):
        inlet_performance(design_busemann_inlet(1.7, 0.9), FlightCondition.at_altitude(1.7, 10000))
