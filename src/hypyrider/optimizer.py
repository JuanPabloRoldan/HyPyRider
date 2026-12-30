"""
Waverider shape optimization in a fixed conical flow.

As in NASA CR-189586 and CR-189587, the leading edge is a curve through five
points, and a Nelder-Mead simplex moves them with skin friction included.
Seen along the freestream, in units of the shock radius at the base, a shape is

    nose     distance of the nose from the cone axis
    tip      azimuth of the wingtip from the centreline (radians)
    bend[3]  distance of the three points between them from the straight line
             joining nose and tip, positive away from the shock

The simplex finds a local optimum, so several starting shapes are tried.

Limit the size (span, volume or volumetric efficiency). Without limits, L/D is
so flat that shapes with spans from 0.7 to 2.3 lengths differ by 2% or less at
Mach 8, and the best nose position runs to the edge of the allowed range.
"""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize

from hypyrider.aerodynamics import analyze
from hypyrider.blunt_leading_edge import blunt_leading_edge
from hypyrider.conical_flow_analyzer import ConicalFlowAnalyzer
from hypyrider.leading_edge import leading_edge_from_planform
from hypyrider.waverider_geometry import LowerSurface, trace_streamlines

STARTS = [
    (0.3, 0.7, 0.0, 0.0, 0.0),
    (0.5, 0.5, 0.0, 0.0, 0.0),
    (0.4, 1.0, 0.1, 0.1, 0.05),
    (0.6, 0.8, -0.05, -0.05, 0.0),
]
INVALID = 1e12  # cost of a shape that cannot be built, far above any that can


@dataclass
class OptimizedWaverider:
    surface: LowerSurface
    performance: dict      # from analyze()
    shape: np.ndarray      # nose, tip, bend[3]
    starts: list           # best objective value from each starting shape


def leading_edge_from_shape(shape, theta_s, length, n_points=31):
    """
    Leading edge for a shape vector (see the module docstring).

    Returns
    -------
    tuple
        (n_points, 3) leading edge, and by how much the shape breaks the rules
        for a valid waverider. That is 0 for a valid shape. Away from the
        centreline the curve must approach the shock and turn steadily outward,
        or the upper and lower surfaces would cross.
    """
    nose, tip, *bend = shape
    broken = max(0.02 - nose, 0) + max(nose - 0.95, 0) + max(0.05 - tip, 0) + max(tip - 0.5 * np.pi, 0)
    if broken:
        return None, broken

    f = np.linspace(0, 1, 5)
    y = -nose + f * (nose - np.cos(tip)) + np.array([0, *bend, 0])
    fine = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n_points)))  # closer together at the nose and tip
    y, z = PchipInterpolator(f, y)(fine), fine * np.sin(tip)

    radius, azimuth = np.hypot(y, z), np.arctan2(z, -y)
    broken = np.maximum(-np.diff(radius), 0).sum() + np.maximum(1e-4 - np.diff(azimuth), 0).sum()
    base_x = length / (1 - nose)
    scale = base_x * np.tan(theta_s)
    return leading_edge_from_planform(y * scale, z * scale, theta_s), broken


def optimize_waverider(condition, cone_angle, length, objective=lambda performance: performance["L_D"], limits=None,
                       starts=STARTS, n_points=31, n_steps=25, max_iterations=600, edge_radius=0.0):
    """
    Finds the leading edge that maximizes an objective.

    Parameters
    ----------
    condition : FlightCondition
        Design point.
    cone_angle : float
        Half-angle of the generating cone in radians.
    length : float
        Vehicle length in metres.
    objective : callable
        Quantity to maximize, from the dict that analyze() returns.
    limits : dict
        {name: (lowest, highest)} for entries of that dict, or "span_to_length"
        or "nose". Use None for no limit on one side.
    starts : list
        Shape vectors to start from.
    n_points, n_steps : int
        Resolution of the surface.
    max_iterations : int
        For each simplex run.
    edge_radius : float
        Radius of the leading edge in metres, 0 for a sharp one. The length is
        then that of the sharp vehicle, before the edge is cut back.

    Returns
    -------
    OptimizedWaverider

    Raises
    ------
    RuntimeError
        If no start leads to a valid shape within the limits.
    """
    limits = limits or {}
    analyzer = ConicalFlowAnalyzer(condition.M, condition.gamma)
    theta_s = analyzer.shock_angle(cone_angle)
    flow_table = analyzer.tabulate_tm_shock_to_cone(theta_s)

    def build(shape):
        leading_edge, broken = leading_edge_from_shape(shape, theta_s, length, n_points)
        if broken:
            return None, None, broken
        surface = LowerSurface(trace_streamlines(flow_table, leading_edge, n_steps), flow_table)
        if edge_radius:
            try:
                surface = blunt_leading_edge(surface, edge_radius)
            except ValueError:  # too thin for the radius
                return None, None, 1.0
        return surface, analyze(surface, condition), 0.0

    def excess(shape, performance):
        """Sum of the relative amounts by which limits are exceeded."""
        values = {**performance, "span_to_length": performance["span"] / performance["length"], "nose": shape[0]}
        total = 0.0
        for name, (lowest, highest) in limits.items():
            if lowest is not None:
                total += max(1 - values[name] / lowest, 0)
            if highest is not None:
                total += max(values[name] / highest - 1, 0)
        return total

    def cost(shape):
        _, performance, broken = build(shape)
        if broken:
            return INVALID * (1 + broken)
        value = objective(performance)
        # Steep enough that breaking a limit never pays
        return -value + 100 * abs(value) * excess(shape, performance)

    best, best_cost, results = None, INVALID, []
    for start in starts:
        shape = np.asarray(start, dtype=float)
        for size in (0.08, 0.03):  # restart once, since a simplex can collapse early
            simplex = np.vstack([shape, shape + size * np.eye(5)])
            run = minimize(cost, shape, method="Nelder-Mead",
                           options={"initial_simplex": simplex, "maxiter": max_iterations,
                                    "xatol": 1e-4, "fatol": 1e-5})
            shape = run.x
        results.append(run.fun)
        if run.fun < best_cost:
            best, best_cost = shape, run.fun

    if best is None or excess(best, build(best)[1]) > 1e-3:
        raise RuntimeError("no valid shape was found within the limits; widen them or give other starting shapes")
    surface, performance, _ = build(best)
    return OptimizedWaverider(surface, performance, best, results)
