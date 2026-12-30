"""Plots altitude against Mach number for constant dynamic pressure."""
import matplotlib.pyplot as plt
import numpy as np

from hypyrider.atmosphere import calculate_pressure

altitudes = np.linspace(0, 80000, 500)
pressures = np.array([calculate_pressure(h) for h in altitudes])
for q in (25331.25, 101325.0):  # Pa
    plt.plot(np.sqrt(2 * q / (1.4 * pressures)), altitudes / 1000, label=f"q = {q / 101325:.2f} atm")
plt.xlabel("Mach number")
plt.ylabel("Altitude (km)")
plt.xlim(0, 20)
plt.ylim(0, 80)
plt.grid(True)
plt.legend()
plt.show()
