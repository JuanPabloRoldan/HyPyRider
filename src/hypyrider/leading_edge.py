"""Leading edges, as (n, 3) arrays of x, y, z from the centreline to the wingtip."""
import numpy as np


def read_leading_edge(path):
    """
    Reads the curve from a Pointwise .nmb file.

    The file has 6 header lines, the number of points, then one point per line.

    Returns
    -------
    np.ndarray
        (n, 3) array of x, y, z.
    """
    with open(path) as file:
        lines = file.readlines()[6:]
    count = int(lines[0])
    return np.array([line.split()[:3] for line in lines[1:count + 1]], dtype=float)


def leading_edge_from_planform(y, z, theta_s):
    """
    Leading edge whose view along the freestream is the curve (y, z).

    Every such curve gives a valid waverider: each point is carried along x to
    where it meets the shock cone, x = sqrt(y^2 + z^2) / tan(theta_s).

    Parameters
    ----------
    y, z : array of float
        Curve in the plane normal to the freestream, from the centreline
        (z = 0) to the wingtip, with y < 0. The wingtip is on the base plane,
        so it must be the point farthest from the cone axis.
    theta_s : float
        Shock angle in radians.

    Returns
    -------
    np.ndarray
        (n, 3) array of x, y, z.
    """
    y, z = np.asarray(y, dtype=float), np.asarray(z, dtype=float)
    return np.column_stack([np.hypot(y, z) / np.tan(theta_s), y, z])
