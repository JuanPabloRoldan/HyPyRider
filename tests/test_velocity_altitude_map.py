import numpy as np
import pytest

from src.velocity_altitude_map import (
    calculate_density,
    calculate_dynamic_pressure,
    calculate_pressure,
    calculate_temperature,
    standard_atmosphere,
)

# U.S. Standard Atmosphere, 1976 (NASA-TM-X-74335), Table I, read from the
# printed table: geopotential altitude (m), T_M (K), P (mb).
TABLE_I = [
    (38000, 245.450, 3.6545),
    (47000, 270.650, 1.1090),
    (51000, 270.650, 6.6938e-1),
    (60000, 245.450, 2.0314e-1),
    (71000, 214.650, 3.9564e-2),
    (80000, 196.650, 8.8627e-3),
]

# Below that: geometric altitude (m), T (K), P (Pa) of the same atmosphere, as
# printed in https://www.pdas.com/atmosTable1SI.html
LOW_ALTITUDE = [
    (0, 288.1, 1.013e5),
    (10000, 223.3, 2.650e4),
    (20000, 216.6, 5.529e3),
    (30000, 226.5, 1.197e3),
]


@pytest.mark.parametrize("H, T, P_mb", TABLE_I)
def test_matches_1976_standard(H, T, P_mb):
    T_calc, P_calc = standard_atmosphere(6356766 * H / (6356766 - H))
    assert np.isclose(T_calc, T, rtol=0, atol=1e-3)
    assert np.isclose(P_calc / 100, P_mb, rtol=1e-4)  # printed to 5 digits


def test_matches_1976_standard_at_86_km_geometric():
    # Same table, geometric-altitude part: T_M = 186.95 K, P = 3.7338e-3 mb
    T, P = standard_atmosphere(86000)
    assert np.isclose(T, 186.95, rtol=0, atol=0.01)
    assert np.isclose(P / 100, 3.7338e-3, rtol=1e-4)


@pytest.mark.parametrize("altitude, T, P", LOW_ALTITUDE)
def test_matches_low_altitude_table(altitude, T, P):
    T_calc, P_calc = standard_atmosphere(altitude)
    assert np.isclose(T_calc, T, rtol=0, atol=0.1)  # this table is cut to 0.1 K
    assert np.isclose(P_calc, P, rtol=6e-4)         # and to 4 digits


def test_altitude_above_model_range_is_rejected():
    with pytest.raises(ValueError):
        calculate_pressure(90000)


def test_calculate_pressure_returns_pascals_not_kilopascals():
    # calculate_pressure() explicitly converts kPa -> Pa; sea-level pressure
    # in Pa is ~1e5, not ~1e2.
    assert calculate_pressure(0) > 50_000


def test_calculate_temperature_sea_level():
    assert np.isclose(calculate_temperature(0), 15.0, atol=1e-6)


def test_calculate_temperature_stratosphere_is_isothermal():
    # Lower stratosphere (11 km - 20 km) is modeled as isothermal.
    assert np.isclose(calculate_temperature(15000), -56.5)
    assert np.isclose(calculate_temperature(20000), -56.5)


def test_calculate_density_sea_level_matches_isa():
    """
    Regression test for a units bug: calculate_density() previously divided
    Pascal-scale pressure by a gas constant scaled for kPa (0.2869),
    producing a density ~1000x too high (~1225 kg/m^3 instead of the
    correct ~1.225 kg/m^3 at sea level).
    """
    p = calculate_pressure(0)
    t = calculate_temperature(0)
    rho = calculate_density(p, t)
    assert np.isclose(rho, 1.225, rtol=0.01)


def test_calculate_dynamic_pressure_formula():
    # q = 0.5 * gamma * p * M^2
    q = calculate_dynamic_pressure(gamma=1.4, p=101325, M=1.0)
    assert np.isclose(q, 0.5 * 1.4 * 101325, rtol=1e-9)


def test_calculate_dynamic_pressure_scales_with_mach_squared():
    q1 = calculate_dynamic_pressure(gamma=1.4, p=101325, M=1.0)
    q2 = calculate_dynamic_pressure(gamma=1.4, p=101325, M=2.0)
    assert np.isclose(q2, 4 * q1, rtol=1e-9)
