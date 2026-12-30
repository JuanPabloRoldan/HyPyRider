"""Axisymmetric method-of-characteristics mesh, marched one row at a time."""
import numpy as np

from hypyrider.moc_solver import AxisymMoC
from hypyrider.point import Point


def build_moc_mesh(M_inf, a_inf, gamma, wall_params, n_rows=50, delta_s=0.1):
    """
    Marches a characteristic mesh downstream from the start of the wall.

    Each row starts on the freestream Mach line from the wall's first point,
    fills in interior points, and closes with a wall point.

    Parameters
    ----------
    M_inf : float
        Freestream Mach number.
    a_inf : float
        Freestream speed of sound (m/s).
    gamma : float
        Specific heat ratio.
    wall_params : dict
        Parabolic wall: {"x1", "r1", "x2", "r2"} (see AxisymMoC).
    n_rows : int
        Rows to march.
    delta_s : float
        Spacing of the rows along the first Mach line, in the wall's unit.

    Returns
    -------
    list of list of Point
        Row i holds up to i + 1 points. The mesh ends early if a
        characteristic no longer meets the wall. That is expected past
        wall_params["x2"], where the parabola does not describe a body.
    """
    q_inf = M_inf * a_inf
    q_max = q_inf * np.sqrt(1 + 2 / ((gamma - 1) * M_inf**2))
    solver = AxisymMoC(q_max, gamma, wall_params)

    x0, r0 = wall_params["x1"], wall_params["r1"]
    mu = np.arcsin(1 / M_inf)
    mesh = [[Point(x0, r0, 0.0, M_inf, q_inf)]]

    for i in range(1, n_rows):
        row = [Point(x0 + i * delta_s * np.cos(mu), r0 + i * delta_s * np.sin(mu), 0.0, M_inf, q_inf)]
        mesh.append(row)
        for j in range(1, i):
            row.append(solver.solve_internal_point(mesh[i - 1][j], row[j - 1]))
        wall_point = solver.solve_wall_point(row[-1])
        if wall_point is None:
            break
        row.append(wall_point)
    return mesh
