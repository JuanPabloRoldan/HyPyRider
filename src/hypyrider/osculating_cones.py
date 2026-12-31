"""
Waveriders made from many cones, for a shock of almost any shape.

    shock = ShockCurve(depth=2.0, half_span=4.0, rise=1.2, flat=1.0)
    surface = build_osculating_surface(M1=8, gamma=1.4, theta_s=theta_s, y=y, z=z, shock=shock)

A single cone gives a shock that is round when seen from behind. Here you draw
the shock in the base plane instead. At every point of the curve the flow is
that of a cone whose shock has the same radius there, and whose axis lies along
the freestream (Sobieczky, Dougherty and Jones, 1990; Chauffour, University of
Maryland thesis, 2004). All cones have the same half-angle, so the shock is
equally strong everywhere. Where the curve is straight the cone is infinitely
large and the flow is that of a wedge: level pressure and no sideways fanning,
which is what an inlet under the vehicle wants.

The method follows the flow in each plane separately and leaves out the
pressure differences between neighbouring planes. docs/limits.md says what
that costs.

Coordinates: x points downstream and y up. The base is at x = depth /
tan(theta_s), so a nose at y = 0 is at x = 0.
"""
from dataclasses import dataclass

import numpy as np

from hypyrider.conical_flow_analyzer import ConicalFlowAnalyzer
from hypyrider.waverider_geometry import LowerSurface, trace_streamlines

# Largest cone, over the depth of the shock. The pressure on it is within 0.1% of that on a wedge
_LARGEST = 1e3


@dataclass(frozen=True)
class ShockCurve:
    """
    Shape of the shock in the base plane: flat in the middle, then rising as a power of z.

        y = -depth                                                       up to z = flat
        y = -depth + rise ((z - flat) / (half_span - flat))^exponent     beyond

    An exponent above 3 also keeps the change of the curvature smooth, and with it the lower surface.
    Any other object with these attributes and an at() method works in its place, if it curves
    upward everywhere and is level at z = 0.
    """
    depth: float
    half_span: float
    rise: float
    flat: float = 0.0
    exponent: float = 4.0

    def __post_init__(self):
        if not (self.depth > 0 and self.rise >= 0 and 0 <= self.flat < self.half_span):
            raise ValueError("a shock curve needs depth > 0, rise >= 0 and 0 <= flat < half_span")
        if self.exponent < 2 or (self.flat > 0 and self.exponent == 2):
            raise ValueError("the exponent must be above 2, or the curvature of the shock would jump")

    def at(self, z):
        """Height y, and its first and second derivative with z."""
        n, width = self.exponent, self.half_span - self.flat
        t = np.maximum(np.asarray(z, dtype=float) - self.flat, 0) / width
        return (-self.depth + self.rise * t**n, self.rise * n * t**(n - 1) / width,
                self.rise * n * (n - 1) * t**(n - 2) / width**2)


def osculating_planes(y, z, theta_s, shock):
    """
    Finds the plane and the cone that belong to each point of a leading edge.

    Parameters
    ----------
    y, z : array of float
        The leading edge seen along the freestream, from the centreline (z = 0)
        to the wingtip, which lies on the shock curve.
    theta_s : float
        Shock angle in radians.
    shock : ShockCurve

    Returns
    -------
    tuple
        (n, 3) leading edge, (n, 3) vertices of the cones, and by how much the
        curve breaks the rules for a valid waverider, 0 if it is valid.
        Towards the wingtip the edge must come closer to the shock, with its
        planes ever further out. No point may lie beyond the axis of its cone.
    """
    y, z = np.asarray(y, dtype=float), np.asarray(z, dtype=float)

    # Foot of the normal from each point to the shock curve, by bisection
    low, high = np.zeros_like(z), np.full_like(z, shock.half_span)
    for _ in range(50):
        foot = 0.5 * (low + high)
        height, slope, _ = shock.at(foot)
        outside = z - foot + (y - height) * slope > 0
        low, high = np.where(outside, foot, low), np.where(outside, high, foot)
    foot = np.where(z <= 0, 0, 0.5 * (low + high))
    height, slope, curve = shock.at(foot)
    miss = np.abs(z - foot + (y - height) * slope).max()
    stretch = np.sqrt(1 + slope**2)
    normal = np.column_stack([1 / stretch, -slope / stretch])  # (y, z), away from the shock
    distance = (y - height) * normal[:, 0] + (z - foot) * normal[:, 1]
    radius = 1 / np.maximum(curve / stretch**3, 1 / (_LARGEST * shock.depth))

    size = shock.half_span
    step = np.diff(z)
    broken = (max(miss / size - 1e-9, 0) + np.maximum(-distance / size - 1e-9, 0).sum()
              + (np.maximum(np.diff(distance), 0) + np.maximum(0.01 * step - np.diff(foot), 0)
                 + np.maximum(-step, 0)).sum() / size
              + np.maximum(1.001 * distance / radius - 1, 0).sum())
    tan, base = np.tan(theta_s), shock.depth / np.tan(theta_s)
    distance[-1] = max(distance[-1], 0)
    edge = np.column_stack([base - distance / tan, y, z])
    axis = np.column_stack([height, foot]) + radius[:, None] * normal
    return edge, np.column_stack([base - radius / tan, axis]), broken


def build_osculating_surface(M1, gamma, theta_s, y, z, shock, n_steps=50):
    """
    Traces the lower surface of a waverider under a shock of a given shape.

    Parameters
    ----------
    M1, gamma : float
        Design Mach number and specific heat ratio.
    theta_s : float
        Shock angle in radians, the same everywhere.
    y, z : array of float
        The leading edge seen along the freestream; see osculating_planes().
    shock : ShockCurve
    n_steps : int
        Cells along each streamline.

    Returns
    -------
    LowerSurface
        Works everywhere a surface from build_lower_surface() does, with
        OffDesignFlow(M1, gamma, theta_s) as its flow away from the design point.

    Raises
    ------
    ValueError
        If the leading edge does not fit the shock.
    """
    edge, vertex, broken = osculating_planes(y, z, theta_s, shock)
    if broken:
        raise ValueError("the leading edge does not fit the shock: towards the wingtip it must come closer to the "
                         "shock and end on it, and the shock may not curve too tightly below it")
    flow_table = ConicalFlowAnalyzer(M1, gamma).tabulate_tm_shock_to_cone(theta_s)
    return LowerSurface(trace_streamlines(flow_table, edge, n_steps, vertex), flow_table, vertex=vertex)
