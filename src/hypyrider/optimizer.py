"""
Waverider shape optimization in a fixed conical flow.

As in NASA CR-189586 and CR-189587, the leading edge is a curve through five
points, and a Nelder-Mead simplex moves them with skin friction included.
Seen along the freestream, in units of the shock radius at the base, a shape is

    nose     distance of the nose from the cone axis
    tip      azimuth of the wingtip from the centreline (radians)
    bend[3]  distance of the three points between them from the straight line
             joining nose and tip, positive away from the shock
    drop     only with an expansion upper surface: how far it falls, see
             add_expansion_surface()

With osculating=True the shock is not round but a ShockCurve, and a shape is

    width    half-span over the length
    rise     of the shock from the centreline to the wingtip, over its depth
    flat     part of the half-span over which the shock is flat
    bend[3]  as above, over the depth of the shock
    drop     as above

The simplex finds a local optimum, so several starting shapes are tried.

Limit the size (span, volume or volumetric efficiency). Without limits, L/D is
so flat that shapes with spans from 0.7 to 2.3 lengths differ by 2% or less at
Mach 8, and the best nose position runs to the edge of the allowed range.

Nothing keeps the best shape stable unless you ask: limit static_margin for a
given centre of gravity, see hypyrider.stability. Give a flap to compare shapes
as they fly, balanced.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize

from hypyrider.aerodynamics import FlightCondition, analyze, trim
from hypyrider.blunt_leading_edge import blunt_leading_edge
from hypyrider.conical_flow_analyzer import ConicalFlowAnalyzer
from hypyrider.leading_edge import leading_edge_from_planform
from hypyrider.leakage import LOWEST_MACH
from hypyrider.off_design_flow import OffDesignFlow
from hypyrider.osculating_cones import ShockCurve, osculating_planes
from hypyrider.stability import pitch, trim_with_flap
from hypyrider.upper_surface import add_expansion_surface
from hypyrider.waverider_geometry import LowerSurface, trace_streamlines

STARTS = [
    (0.3, 0.7, 0.0, 0.0, 0.0),
    (0.5, 0.5, 0.0, 0.0, 0.0),
    (0.4, 1.0, 0.1, 0.1, 0.05),
    (0.6, 0.8, -0.05, -0.05, 0.0),
]
OSCULATING_STARTS = [
    (0.35, 0.4, 0.3, 0.1, 0.1, 0.05),
    (0.4, 0.2, 0.3, 0.05, 0.05, 0.03),
    (0.3, 0.6, 0.1, 0.1, 0.1, 0.05),
    (0.43, 0.5, 0.7, 0.12, 0.11, 0.04),
]
START_DROP = 0.2
# What pitch() and trim_with_flap() add to analyze(). With legs, limits on these hold on every leg
PITCH = {"x_trim", "x_neutral", "x_cg", "y_cg", "static_margin", "Cm_cg", "CN_alpha", "Cm_alpha", "Cm_cg_alpha",
         "deflection_deg"}
INVALID = 1e12  # cost of a shape that cannot be built, far above any that can


@dataclass
class Leg:
    """
    Part of a flight, at one condition.

    distance is in any unit, since only the shares count. The vehicle flies at
    alpha_deg if that is given, else at the angle of attack that gives the lift
    (newtons), else at that of the best lift-to-drag ratio.
    """
    condition: FlightCondition
    distance: float = 1.0
    lift: float = None
    alpha_deg: float = None


@dataclass
class OptimizedWaverider:
    surface: LowerSurface
    performance: dict      # from analyze()
    shape: np.ndarray      # see the module docstring
    starts: list           # best objective value from each starting shape
    legs: list = field(default_factory=list)  # from trim(), or pitch() if stability was asked for; one for each leg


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


def osculating_shape(shape, theta_s, length, n_points=31):
    """
    Leading edge and cones for a shape vector with osculating=True (see the module docstring).

    Returns
    -------
    tuple
        (n_points, 3) leading edge, (n_points, 3) vertices of the cones, the
        ShockCurve, and by how much the shape breaks the rules for a valid
        waverider, 0 for a valid one.
    """
    width, rise, flat, *bend = shape
    broken = max(0.05 - width, 0) + max(width - 2, 0) + max(-rise, 0) + max(-flat, 0) + max(flat - 0.9, 0)
    if broken:
        return None, None, None, broken
    depth = length * np.tan(theta_s)
    shock = ShockCurve(depth, width * length, rise * depth, flat * width * length)
    f = np.linspace(0, 1, 5)
    y = f * (rise - 1) + np.array([0, *bend, 0])
    fine = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n_points)))  # closer together at the nose and tip
    front = PchipInterpolator(f, y)(fine) * depth
    edge, vertex, broken = osculating_planes(front, fine * width * length, theta_s, shock)
    return edge, vertex, shock, broken


def fly(surface, flow, legs, flap=None, cg=None):
    """
    Performance on each leg, and L/D averaged over the distance flown.

    With a flap the vehicle is balanced about cg on every leg, see trim_with_flap().

    Drag times distance adds up, so at constant weight the average of D/L counts.
    """
    def at(leg):
        if flap is not None:
            lift = leg.lift if leg.alpha_deg is None else None
            return trim_with_flap(surface, leg.condition, flow, flap, cg, lift, leg.alpha_deg)
        if leg.alpha_deg is None:
            return trim(surface, leg.condition, flow, leg.lift)
        return {**analyze(surface, leg.condition, flow, leg.alpha_deg), "alpha_deg": leg.alpha_deg}

    results = [at(leg) for leg in legs]
    distances = np.array([leg.distance for leg in legs])
    if min(result["CL"] for result in results) <= 0:
        raise ValueError("the vehicle has no lift on one of the legs")
    return results, distances.sum() / np.sum(distances / [result["L_D"] for result in results])


def optimize_waverider(condition, cone_angle, length, objective=None, limits=None,
                       starts=None, n_points=31, n_steps=25, max_iterations=600, edge_radius=0.0,
                       expansion=False, legs=(), cg=None, flap=None, osculating=False):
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
        Quantity to maximize, from the dict that analyze() returns. The default
        is L_D, or L_D_flight if there are legs.
    limits : dict
        {name: (lowest, highest)} for entries of that dict, or "span_to_length",
        "nose" (one cone) or "flat" (osculating). Use None for no limit on one side. Entries that pitch()
        adds, such as "static_margin" and "x_trim", are allowed too. With legs
        they must hold on every leg, otherwise at the design point.
    starts : list
        Shape vectors to start from, without the drop. The default is STARTS, or OSCULATING_STARTS.
    n_points, n_steps : int
        Resolution of the surface.
    max_iterations : int
        For each simplex run.
    edge_radius : float
        Radius of the leading edge in metres, 0 for a sharp one. The length is
        then that of the sharp vehicle, before the edge is cut back.
    expansion : bool
        Shape the upper surface by an expansion, with its drop as one more
        variable. Each start is first optimized with a freestream-aligned upper
        surface, so the result is never worse than that. About 10 times slower.
    legs : list of Leg
        Flight conditions away from the design point to optimize for. Adds
        L_D_flight, see fly(), to the performance. Shapes that cannot fly a leg
        are refused. The design point only counts if it is one of the legs. No
        leg may be below half the design Mach number, see leakage_factors().
    cg : tuple of float, or "centroid"
        Centre of gravity for the stability limits, see pitch(). By default it
        is wherever the vehicle balances, on each leg.
    flap : Flap
        Needs a cg. Every shape is then compared with the flap set so that it
        balances, at the design point without incidence and on every leg.
        Shapes that the flap cannot balance are refused. Adds deflection_deg.
        About 10 times slower.
    osculating : bool
        Let the shock take other shapes than round, see hypyrider.osculating_cones.
        cone_angle then sets the strength of the shock.

    Returns
    -------
    OptimizedWaverider

    Raises
    ------
    RuntimeError
        If no start leads to a valid shape within the limits.
    """
    limits = limits or {}
    if ("nose" if osculating else "flat") in limits:
        raise ValueError("the nose can be limited only with a single cone, and flat only with osculating=True")
    starts = starts or (OSCULATING_STARTS if osculating else STARTS)
    n_shape = len(starts[0])
    slowest = min((leg.condition.M for leg in legs), default=condition.M)
    if slowest < LOWEST_MACH * condition.M * (1 - 1e-9):
        raise ValueError(f"a leg at Mach {slowest:g} is below half the design Mach number, where the lift is not known")
    objective = objective or (lambda performance: performance["L_D_flight" if legs else "L_D"])
    analyzer = ConicalFlowAnalyzer(condition.M, condition.gamma)
    theta_s = analyzer.shock_angle(cone_angle)
    flow_table = analyzer.tabulate_tm_shock_to_cone(theta_s)

    if flap is not None and cg is None:
        raise ValueError("a flap needs a centre of gravity to balance the vehicle about; give cg")
    pitching = cg is not None or bool(PITCH & set(limits))
    flow = OffDesignFlow(condition.M, condition.gamma, theta_s) if legs or pitching else None

    n_characteristics = 20  # coarse while searching, typically within 1% on L/D

    def fly_all(surface):
        results, L_D = fly(surface, flow, legs, flap, cg)
        if pitching and flap is None:
            results = [{**pitch(surface, leg.condition, flow, result["alpha_deg"], cg),
                        "alpha_deg": result["alpha_deg"]} for leg, result in zip(legs, results)]
        return results, L_D

    def build(shape):
        """The surface, its performance, that on each leg, and by how much the shape cannot be built."""
        vertex = None
        if osculating:
            leading_edge, vertex, _, broken = osculating_shape(shape[:n_shape], theta_s, length, n_points)
        else:
            leading_edge, broken = leading_edge_from_shape(shape[:n_shape], theta_s, length, n_points)
        drop = shape[n_shape] if len(shape) > n_shape else 0.0
        if drop < 0:
            broken += -drop
        if broken:
            return None, None, [], broken
        grid = trace_streamlines(flow_table, leading_edge, n_steps, 0.0 if vertex is None else vertex)
        surface = LowerSurface(grid, flow_table, vertex=vertex)
        if edge_radius:
            try:
                surface = blunt_leading_edge(surface, edge_radius)
            except ValueError:  # too thin for the radius
                return None, None, [], 1.0
        try:
            surface = add_expansion_surface(surface, condition.M, condition.gamma, drop,
                                            n_characteristics=n_characteristics)
        except ValueError:  # a smaller drop is always possible
            return None, None, [], drop
        flights = []
        try:
            if flap is not None:
                performance = trim_with_flap(surface, condition, flow, flap, cg, alpha_deg=0.0)
            else:
                performance = pitch(surface, condition, flow, cg=cg) if pitching else analyze(surface, condition)
            if legs:
                flights, performance["L_D_flight"] = fly_all(surface)
        except ValueError:  # the shock detaches, or the lift is out of reach
            return None, None, [], 1.0
        return surface, performance, flights, 0.0

    def excess(shape, performance, flights):
        """Sum of the amounts by which limits are exceeded, relative to the limit unless that is zero."""
        total = 0.0
        for name, (lowest, highest) in limits.items():
            if name == "span_to_length":
                values = [performance["span"] / performance["length"]]
            elif name in ("nose", "flat"):
                values = [shape[2 if name == "flat" else 0]]
            else:
                values = [result[name] for result in (flights if flights and name in PITCH else [performance])]
            if lowest is not None:
                total += max(lowest - min(values), 0) / (abs(lowest) or 1)
            if highest is not None:
                total += max(max(values) - highest, 0) / (abs(highest) or 1)
        return total

    def cost(shape):
        _, performance, flights, broken = build(shape)
        if broken:
            return INVALID * (1 + broken)
        value = objective(performance)
        # Steep enough that breaking a limit never pays
        return -value + 100 * abs(value) * excess(shape, performance, flights)

    def search(shape, sizes=(0.08, 0.03)):
        for size in sizes:  # restart once, since a simplex can collapse early
            simplex = np.vstack([shape, shape + size * np.eye(len(shape))])
            run = minimize(cost, shape, method="Nelder-Mead",
                           options={"initial_simplex": simplex, "maxiter": max_iterations,
                                    "xatol": 1e-4, "fatol": 1e-5})
            shape = run.x
        return shape, run.fun

    best, best_cost, results, straight_shapes = None, INVALID, [], []
    for start in starts:
        found = [search(np.asarray(start, dtype=float))]
        if expansion:
            straight, value = found[0]
            straight_shapes.append(np.append(straight, 0.0))
            found = [(np.append(straight, 0.0), value), search(np.append(straight, START_DROP))]
        shape, value = min(found, key=lambda pair: pair[1])
        results.append(value)
        if value < best_cost:
            best, best_cost = shape, value

    if expansion and best is not None and best[n_shape] > 0:
        n_characteristics = 60
        best = min([search(best, sizes=(0.01,))[0], *straight_shapes], key=cost)
    if best is None or excess(best, *build(best)[1:3]) > 1e-3:
        raise RuntimeError("no valid shape was found within the limits; widen them or give other starting shapes")
    surface, performance, flights, _ = build(best)
    return OptimizedWaverider(surface, performance, best, results, flights)
