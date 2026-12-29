"""Builds the Mach 10 waverider lower surface and its pressures at the design point.

    python examples/design_point.py [output folder]
"""
import sys
from pathlib import Path

import numpy as np

from hypyrider.atmosphere import calculate_dynamic_pressure, calculate_pressure
from hypyrider.isentropic_relations_solver import IsentropicRelationsSolver
from hypyrider.leading_edge import read_leading_edge
from hypyrider.lower_surface_pressure_solver import SurfaceMeshAnalyzer
from hypyrider.oblique_shock_solver import ObliqueShockSolver
from hypyrider.waverider_geometry import build_lower_surface

M, GAMMA, THETA_S, ALTITUDE = 10, 1.2, np.radians(20), 30000
DATA = Path(__file__).parent.parent / "data"

out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
out.mkdir(exist_ok=True)

surface = build_lower_surface(M, GAMMA, THETA_S, read_leading_edge(DATA / "leading_edge_m10_20deg.nmb"))
surface.write_stl(out / "lower_surface.stl")
surface.write_streamlines(out / "streamlines.dat")

p_inf = calculate_pressure(ALTITUDE)
shock = ObliqueShockSolver(GAMMA).calculate_post_shock_conditions(M, THETA_S)
p2_p0 = IsentropicRelationsSolver(GAMMA).isentropic_relations(shock["M2"])["Static Pressure Ratio (p/p0)"]

analyzer = SurfaceMeshAnalyzer(str(out / "lower_surface.stl"))
analyzer.analyze_mesh([1, 0, 0])
analyzer.calculate_exact_pressure_coefficients_cell(
    surface.flow_table, {"P0": shock["P2_P1"] * p_inf / p2_p0}, p_inf, calculate_dynamic_pressure(GAMMA, p_inf, M))
analyzer.calculate_newtonian_pressure_coefficients_cell()
analyzer.export_to_vtk(str(out / "lower_surface.vtk"))

print("Averages over the wetted area of the lower surface:")
for name in ("Cp_exact", "Cl_exact", "Cd_exact", "Cp_newtonian", "Cl_newtonian", "Cd_newtonian"):
    print(f"  {name:13s} {analyzer.Cp_entire_vehicle(getattr(analyzer, 'cell_' + name)):.5f}")
