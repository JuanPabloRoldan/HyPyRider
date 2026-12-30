"""Vertex of the Mach cone through a leading edge (Bowcutt, Eqn 2.18)."""
import numpy as np


def mach_cone_vertex(leading_edge, M):
    """
    Finds the vertex of the freestream Mach cone, with its axis along x, that
    passes through both the nose and the wingtip.

    Parameters
    ----------
    leading_edge : array of float
        (n, 3) points from the nose (z = 0) to the wingtip, facing -y.
    M : float
        Freestream Mach number.

    Returns
    -------
    np.ndarray
        x, y, z of the vertex, in the frame and unit of the leading edge. It
        lies in the plane z = 0.
    """
    leading_edge = np.asarray(leading_edge, dtype=float)
    length = leading_edge[:, 0].max()
    (x_v, y_v, _), (_, y_wt, z_wt) = leading_edge[[0, -1]] * [1, -1, 1] / length  # y positive downward

    tan_mu = np.tan(np.arcsin(1 / M))
    c = y_v + x_v * tan_mu - y_wt
    x_e = (c**2 + z_wt**2 - tan_mu**2) / (2 * tan_mu * (c - tan_mu))
    # The nose lies straight above the axis at the cone's radius. Eqn 2.18b gives
    # the same height as a square root, positive only for a wingtip above the axis.
    y_e = y_v + (x_v - x_e) * tan_mu
    return np.array([x_e, -y_e, 0.0]) * length
