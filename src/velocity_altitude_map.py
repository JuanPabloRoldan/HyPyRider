import matplotlib.pyplot as plt
import numpy as np

# U.S. Standard Atmosphere, 1976, below 86 km. Layers are defined in
# geopotential altitude: (base height [m], temperature gradient [K/m]).
R_AIR = 8314.32 / 28.9644      # J/(kg K)
G0 = 9.80665                   # m/s^2
EARTH_RADIUS = 6356766.0       # m, relates geometric to geopotential altitude
KELVIN_OFFSET = 273.15
P_SEA_LEVEL = 101325.0         # Pa
T_SEA_LEVEL = 288.15           # K
MAX_ALTITUDE = 86000.0         # m, geometric; the hydrostatic layers end here
LAYERS = [
    (0.0, -0.0065),
    (11000.0, 0.0),
    (20000.0, 0.001),
    (32000.0, 0.0028),
    (47000.0, 0.0),
    (51000.0, -0.0028),
    (71000.0, -0.002),
]


def _layer_pressure(T_base, lapse, dh):
    '''Pressure ratio p/p_base at height dh above a layer base (hydrostatic, ideal gas).'''
    if lapse == 0.0:
        return np.exp(-G0 * dh / (R_AIR * T_base))
    return (1 + lapse * dh / T_base) ** (-G0 / (R_AIR * lapse))


def standard_atmosphere(altitude):
    '''
    U.S. Standard Atmosphere, 1976.

    Parameters
    ----------
    altitude : float
        Geometric altitude in meters, up to 86 km.

    Returns
    -------
    tuple of float
        Temperature in kelvin and pressure in Pascals. The temperature is the
        molecular-scale temperature, which is the one that belongs in the ideal
        gas law with a constant gas constant. The kinetic temperature is the
        same below 80 km and at most 0.05% lower at 86 km.

    Raises
    ------
    ValueError
        If the altitude is not in the range the model covers.
    '''
    if not -5000.0 <= altitude <= MAX_ALTITUDE:
        raise ValueError(f"altitude must be between -5 km and 86 km, got {altitude} m")

    h = EARTH_RADIUS * altitude / (EARTH_RADIUS + altitude)
    T_base, P_base = T_SEA_LEVEL, P_SEA_LEVEL
    for (h_base, lapse), (h_top, _) in zip(LAYERS, LAYERS[1:] + [(np.inf, None)]):
        if h <= h_top:
            break
        P_base *= _layer_pressure(T_base, lapse, h_top - h_base)
        T_base += lapse * (h_top - h_base)
    dh = h - h_base
    return T_base + lapse * dh, P_base * _layer_pressure(T_base, lapse, dh)


def calculate_pressure(altitude):
    '''
    Calculates atmospheric pressure (1976 standard atmosphere).

    Parameters
    ----------
    altitude : float
        Geometric altitude in meters, up to 86 km.

    Returns
    -------
    float
        Atmospheric pressure in Pascals.
    '''
    return standard_atmosphere(altitude)[1]


def calculate_temperature(altitude):
    '''
    Calculates atmospheric temperature (1976 standard atmosphere).

    Parameters
    ----------
    altitude : float
        Geometric altitude in meters, up to 86 km.

    Returns
    -------
    float
        Temperature in Celsius.
    '''
    return standard_atmosphere(altitude)[0] - KELVIN_OFFSET

def calculate_density(pressure, temperature):
    '''
    Calculates air density using the ideal gas law.

    Parameters
    ----------
    pressure : float
        Atmospheric pressure in Pascals.
    temperature : float
        Atmospheric temperature in Celsius.

    Returns
    -------
    float
        Air density in kg/m^3.
    '''
    return pressure / (R_AIR * (temperature + KELVIN_OFFSET))

def calculate_dynamic_pressure(gamma, p, M):
    '''
    Calculates dynamic pressure for a given Mach number, specific heat ratio, and pressure.

    Parameters
    ----------
    gamma : float
        Specific heat ratio (e.g., 1.4 for air).
    p : float
        Static pressure in Pascals.
    M : float
        Mach number.

    Returns
    -------
    float
        Dynamic pressure in Pascals.
    '''
    return 0.5 * gamma * p * M ** 2

def plot_altitude_vs_mach(gamma, dynamic_pressures):
    '''
    Plots altitude vs. Mach number for various dynamic pressures.

    Parameters
    ----------
    gamma : float
        Specific heat ratio (e.g., 1.4 for air).
    dynamic_pressures : list of float
        List of dynamic pressure values in Pascals to be plotted.

    Returns
    -------
    None
    '''
    # Create altitude range (in meters)
    altitudes = np.linspace(0, 45000, 500)

    plt.figure(figsize=(10, 8))

    for idx, q in enumerate(dynamic_pressures):
        mach_numbers = []
        for altitude in altitudes:
            pressure = calculate_pressure(altitude)
            # Calculate Mach number for given dynamic pressure (q)
            mach = np.sqrt((2 * q) / (gamma * pressure))
            mach_numbers.append(mach)

        # Convert dynamic pressure from Pascals to atm for labeling
        q_atm = q / 101325
        plt.plot(mach_numbers, altitudes / 1000, label=f"q = {q_atm:.2f} atm",
                 linewidth=2.5)

    # Add labels, legend, and grid
    plt.title("Altitude vs. Mach Number", fontsize=14)
    plt.xlabel("Mach Number", fontsize=12)
    plt.xlim(0, 20)
    plt.ylabel("Altitude (km)", fontsize=12)
    plt.ylim(0, 80)  # Enforce y-axis range from 0 to 80 km
    plt.grid(True)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    gamma = 1.4  # Specific heat ratio for air
    dynamic_pressures = [25331.25, 101325]  # Dynamic pressure values in Pascals

    plot_altitude_vs_mach(gamma, dynamic_pressures)
