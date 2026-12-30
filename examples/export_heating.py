"""Exports the heating of a 10 m, Mach 8 waverider for a heat-shield code: one cruise point, then a glide.

    python examples/export_heating.py [output folder]

The mission is a placeholder, not a requirement: a ten-minute glide from Mach 8.7 at 41 km.
"""
import sys
from pathlib import Path

import numpy as np

from hypyrider.aerodynamics import FlightCondition
from hypyrider.aerotherm_export import design_point_trajectory, export_case
from hypyrider.optimizer import optimize_waverider
from hypyrider.trajectory import entry_trajectory

M_DESIGN, EDGE_RADIUS = 8.0, 0.010
out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")

best = optimize_waverider(FlightCondition.at_altitude(M_DESIGN, 30000), cone_angle=np.radians(7), length=10.0,
                          edge_radius=EDGE_RADIUS,
                          limits={"volumetric_efficiency": (0.15, None), "span_to_length": (None, 0.8)})
print(f"L/D {best.performance['L_D']:.2f}, length {best.performance['length']:.2f} m")

cruise = design_point_trajectory(M_DESIGN, 30000, duration=600)
glide = entry_trajectory(n_points=121, V0=2750, flight_path_deg=-0.15, altitude0=41000,
                         ballistic_coefficient=6000, lift_to_drag=4.0, t_end=600)
for name, trajectory in (("aerotherm_design_point", cruise), ("aerotherm_glide", glide)):
    print("wrote", export_case(out / name, best.surface, M_DESIGN, trajectory,
                               notes="EXAMPLE. The mission is a placeholder."))
