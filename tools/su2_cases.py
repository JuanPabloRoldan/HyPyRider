"""
Cases for SU2 (https://su2code.github.io) that check marching_euler and add what it leaves out, viscosity.

    python tools/su2_cases.py cases            the full set
    python tools/su2_cases.py small --small    the same at low resolution, to try the setup

One folder per case, with mesh.su2 and euler.cfg, or rans_start.cfg and
rans.cfg, which continues from it. The vehicle is a Mach 8
waverider, 10 m long, at 30 km, with three leading-edge radii, at Mach 8 and
at Mach 4. The mesh is a stack of the solver's own cross sections. Like the
march it starts a little behind the nose, where the freestream comes in, and
covers one half of the vehicle. In SU2 lift is along z and span along y.

expected.csv holds the marched forces on the same stretch, without friction,
in SU2's coefficients (reference area 1 m^2, one half of the vehicle). SU2's
CMy is the pitching moment about the cone vertex, 10 m ahead of the sharp nose.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from hypyrider.atmosphere import standard_atmosphere
from hypyrider.conical_flow_analyzer import ConicalFlowAnalyzer
from hypyrider.leakage import marching_setup, smooth_blunt_waverider
from hypyrider.marching_euler import _Grid, march
from hypyrider.optimizer import leading_edge_from_shape
from hypyrider.waverider_geometry import build_lower_surface

M_DESIGN, CONE, SHAPE, LENGTH, ALTITUDE = 8.0, np.radians(7), (0.5, 0.7, 0.03, 0.04, 0.03), 10.0, 30e3
FLIGHTS = {8: (0.0, 1000.0), 4: (4.0, 500.0)}  # Mach number: angle of attack (deg), wall temperature (K)
RADII = (1 / 150, 1 / 300, 1 / 600)  # over the length
FIRST_CELL = 5e-5  # m, for y+ of about 1

COMMON = """MATH_PROBLEM= DIRECT
MACH_NUMBER= {M}
AOA= {alpha}
SIDESLIP_ANGLE= 0
INIT_OPTION= TD_CONDITIONS
FREESTREAM_OPTION= TEMPERATURE_FS
FREESTREAM_PRESSURE= {p}
FREESTREAM_TEMPERATURE= {T}
REF_AREA= 1.0
REF_LENGTH= 1.0
REF_ORIGIN_MOMENT_X= 0.0
REF_ORIGIN_MOMENT_Y= 0.0
REF_ORIGIN_MOMENT_Z= 0.0
REF_DIMENSIONALIZATION= FREESTREAM_VEL_EQ_MACH
MARKER_SYM= ( symmetry )
MARKER_FAR= ( farfield, inlet )
MARKER_SUPERSONIC_OUTLET= ( outlet )
MARKER_MONITORING= ( body )
MARKER_PLOTTING= ( body )
NUM_METHOD_GRAD= GREEN_GAUSS
CONV_NUM_METHOD_FLOW= AUSM
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN_WANG
VENKAT_LIMITER_COEFF= 0.05
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_ITER= 10
LINEAR_SOLVER_ERROR= 1E-2
CFL_ADAPT= YES
CONV_FIELD= RMS_DENSITY
CONV_RESIDUAL_MINVAL= -12
MESH_FILENAME= mesh.su2
TABULAR_FORMAT= CSV
VOLUME_OUTPUT= ( COORDINATES, SOLUTION, PRIMITIVE )
WRT_RESTART_COMPACT= NO
RESTART_FILENAME= {result}
OUTPUT_FILES= ( RESTART, SURFACE_CSV, SURFACE_PARAVIEW )
OUTPUT_WRT_FREQ= 500
WRT_FORCES_BREAKDOWN= YES
SCREEN_WRT_FREQ_INNER= 20
SCREEN_OUTPUT= ( INNER_ITER, RMS_DENSITY, LIFT, DRAG, AVG_CFL )
HISTORY_OUTPUT= ( ITER, RMS_RES, AERO_COEFF, CFL_NUMBER )
"""
EULER = """SOLVER= EULER
MARKER_EULER= ( body )
MUSCL_FLOW= YES
LINEAR_SOLVER_PREC= LU_SGS
CFL_NUMBER= 0.5
CFL_ADAPT_PARAM= ( 0.5, 1.1, 0.5, 20.0 )
ITER= 400
"""
RANS = """SOLVER= RANS
KIND_TURB_MODEL= SST
SST_OPTIONS= V2003m
MARKER_ISOTHERMAL= ( body, {T_wall} )
VISCOSITY_MODEL= SUTHERLAND
MU_REF= 1.716E-5
MU_T_REF= 273.15
SUTHERLAND_CONSTANT= 110.4
FREESTREAM_TURBULENCEINTENSITY= 0.001
FREESTREAM_TURB2LAMVISCRATIO= 1.0
CONV_NUM_METHOD_TURB= SCALAR_UPWIND
MUSCL_TURB= NO
LINEAR_SOLVER_PREC= ILU
CFL_REDUCTION_TURB= 0.5
"""
# Second order from the freestream diverges at Mach 8, so a first-order run goes first
RANS_START = """MUSCL_FLOW= NO
CFL_NUMBER= 0.1
CFL_ADAPT_PARAM= ( 0.5, 1.05, 0.1, 10.0 )
ITER= 2000
"""
RANS_FINAL = """RESTART_SOL= YES
SOLUTION_FILENAME= start.dat
MUSCL_FLOW= YES
CFL_NUMBER= 1.0
CFL_ADAPT_PARAM= ( 0.5, 1.05, 0.1, 3.0 )
ITER= 20000
"""


def write_mesh(path, nodes):
    """Hexahedra from nodes[i, j, k]: station, away from the body, around it from the lower to the upper centreline."""
    index = np.arange(nodes[..., 0].size).reshape(nodes.shape[:3])

    def quads(a):
        return np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]], axis=-1).reshape(-1, 4)

    cells = np.concatenate([np.stack([quads(index[:, :, k]), quads(index[:, :, k + 1])], axis=1).reshape(-1, 8)
                            for k in range(index.shape[2] - 1)])
    markers = {"body": quads(index[:, 0]), "farfield": quads(index[:, -1]), "inlet": quads(index[0]),
               "outlet": quads(index[-1]), "symmetry": np.concatenate([quads(index[:, :, k]) for k in (0, -1)])}
    with open(path, "w") as f:
        f.write(f"NDIME= 3\nNELEM= {len(cells)}\n")
        np.savetxt(f, np.column_stack([np.full(len(cells), 12), cells]), fmt="%d")
        f.write(f"NPOIN= {index.size}\n")
        np.savetxt(f, nodes.reshape(-1, 3), fmt="%.13g")
        f.write(f"NMARK= {len(markers)}\n")
        for name, faces in markers.items():
            f.write(f"MARKER_TAG= {name}\nMARKER_ELEMS= {len(faces)}\n")
            np.savetxt(f, np.column_stack([np.full(len(faces), 9), faces]), fmt="%d")
    return len(cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--small", action="store_true", help="low resolution, to try the setup")
    parser.add_argument("--only", help="only cases with this in their name")
    args = parser.parse_args()
    sizes = {"euler": (40, 80, 60), "rans": (50, 60, 40)} if args.small else {
        "euler": (80, 160, 160), "rans": (110, 160, 160)}  # cells away from the body, around it, along it

    theta_s = ConicalFlowAnalyzer(M_DESIGN, 1.4).shock_angle(CONE)
    edge, _ = leading_edge_from_shape(SHAPE, theta_s, LENGTH)
    sharp = build_lower_surface(M_DESIGN, 1.4, theta_s, edge, 20)
    T, p = standard_atmosphere(ALTITUDE)
    rows = []
    for radius in RADII:
        surface = smooth_blunt_waverider(sharp, M_DESIGN, 1.4, radius * LENGTH)
        for M, (alpha, T_wall) in FLIGHTS.items():
            body, x_start, depth = marching_setup(surface, M, 1.4, alpha)
            force = None
            for kind, (n_out, n_around, n_x) in sizes.items():
                name = f"{kind}_mach{M}_radius{1e3 * radius * LENGTH:.0f}mm"
                if args.only and args.only not in name:
                    continue
                folder = args.folder / name
                folder.mkdir(parents=True, exist_ok=True)
                grid = _Grid(body, depth, n_out, n_around, 10 if args.small else 16,
                             FIRST_CELL if kind == "rans" else None)
                stations = np.linspace(x_start, body.x_end, n_x + 1)
                nodes = np.array([np.stack([np.full_like(y, x), z, y], axis=-1)
                                  for x in stations for y, z in [grid.nodes(x)]])
                cells = write_mesh(folder / "mesh.su2", nodes)
                viscous = RANS.format(T_wall=T_wall)
                runs = {"euler": EULER} if kind == "euler" else {
                    "rans_start": viscous + RANS_START, "rans": viscous + RANS_FINAL}
                for run, settings in runs.items():
                    (folder / f"{run}.cfg").write_text(settings + COMMON.format(
                        M=M, alpha=alpha, p=p, T=T, result="start.dat" if run == "rans_start" else "restart.dat"))
                if force is None:
                    force = march(body, M, x_start, body.x_end, np.radians(alpha), depth=depth, lowest_pressure=0,
                                  n_out=30, n_around=60).force[-1] / (0.7 * M**2)
                a = np.radians(alpha)
                rows.append([name, cells, force[1] * np.cos(a) - force[0] * np.sin(a),
                             force[0] * np.cos(a) + force[1] * np.sin(a)])
                print(*rows[-1])
    with open(args.folder / "expected.csv", "w", newline="") as f:
        csv.writer(f).writerows([["case", "cells", "CL_marched", "CD_marched"], *rows])


if __name__ == "__main__":
    main()
