"""Optimizes a 10 m, Mach 8 waverider at 30 km for lift-to-drag ratio.

    python examples/optimize.py [output folder] [expansion]

Add the word expansion to shape the upper surface too (about 2 minutes).
"""
import sys
from pathlib import Path

import numpy as np

from hypyrider.aerodynamics import FlightCondition
from hypyrider.optimizer import optimize_waverider

condition = FlightCondition.at_altitude(8.0, 30000, T_wall=1000.0, transition_reynolds=0)
best = optimize_waverider(condition, cone_angle=np.radians(7), length=10.0,
                          limits={"volumetric_efficiency": (0.15, None), "span_to_length": (None, 0.8)},
                          expansion="expansion" in sys.argv[2:])

for name, value in best.performance.items():
    print(f"{name:22s} {value:.5g}")
print("L/D from each starting shape:", *(f"{-cost:.4f}" for cost in best.starts))

out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
out.mkdir(exist_ok=True)
best.surface.write_stl(out / "optimized_lower_surface.stl", both_sides=True)
if best.surface.upper is not None:
    best.surface.upper.write_stl(out / "optimized_upper_surface.stl", both_sides=True)
