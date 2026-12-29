import numpy as np
import pytest

from src.velocity_altitude_map import (
    calculate_density,
    calculate_dynamic_pressure,
    calculate_pressure,
    calculate_temperature,
    standard_atmosphere,
)

# Geometric altitude (m), temperature (K), pressure (Pa) of the 1976 standard
# atmosphere, as printed in https://www.pdas.com/atmosTable1SI.html
PUBLISHED = [
    (0, 288.1, 1.013e5),
    (10000, 223.3, 2.650e4),
    (20000, 216.6, 5.529e3),
    (30000, 226.5, 1.197e3),
    (40000, 250.4, 2.871e2),
    (50000, 270.6, 7.977e1),
    (60000, 247.0, 2.196e1),
    (70000, 219.6, 5.220e0),
    (80000, 198.6, 1.052e0),
]


@pytest.mark.parametrize("altitude, T, p", PUBLISHED)
def test_matches_published_1976_table(altitude, T, p):
    T_calc, p_calc = standard_atmosphere(altitude)
    assert np.isclose(T_calc, T, rtol=0, atol=0.1)  # table is cut to 0.1 K
    assert np.isclose(p_calc, p, rtol=6e-4)         # and to 4 digits


def test_matches_nasa_sp398_at_71_km_geopotential():
    # NASA SP-398, Table 1: T = 214.650 K, P = 3.956420e-2 mbar at 71 km
    # geopotential, which is 6356.766 * 71 / (6356.766 - 71) km geometric.
    T, p = standard_atmosphere(6356766 * 71000 / (6356766 - 71000))
    assert np.isclose(T, 214.650, rtol=0, atol=1e-6)
    assert np.isclose(p, 3.956420, rtol=1e-6)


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
