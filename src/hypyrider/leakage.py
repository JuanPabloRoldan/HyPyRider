"""
Lift lost because the shock does not seal the leading edge.

analyze() takes the pressure on the lower surface from a flow that ends at the
leading edge. march() has no such seam. leakage_from_march() runs it on the
real shape with a rounded edge and gives the ratio of the forces from the two,
in about ten seconds.

leakage_factors() is a fit to such runs that costs nothing. Below the design
Mach number the shock of the generating cone is wider than the leading edge,
and pressure leaks out through the gap. The measure of it is

    gap = (tan(shock angle now) - tan(design shock angle)) * length / half-span

The runs cover five cones (Mach 4 to 10, half-angles of 6 to 11 deg), two or
three planforms each, 0.5 to 1.25 times the design Mach number and 0 to 8 deg
of incidence. Their edge radius is 1/300 of the length; from 1/1200 to 1/150
the factors change by at most 5%. So the radius is not a variable of the fit:
what a blunter edge costs is planform and edge drag, which
blunt_leading_edge() and analyze() already count.
"""
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline

from hypyrider.aerodynamics import FlightCondition, _cells, _edge_cells, _load, upper_grid
from hypyrider.blunt_leading_edge import blunt_leading_edge
from hypyrider.conical_flow_analyzer import ConicalFlowAnalyzer
from hypyrider.marching_euler import Body, march
from hypyrider.off_design_flow import flat_upper_surface
from hypyrider.waverider_geometry import build_lower_surface

LOWEST_MACH = 0.5  # of the runs behind leakage_factors(), over the design Mach number
LARGEST_GAP = 1.25  # of the same runs


@lru_cache(maxsize=1024)
def _shock_slope(M, gamma, cone_angle):
    return float(np.tan(ConicalFlowAnalyzer(M, gamma).shock_angle(cone_angle)))


def leakage_factors(surface, M, gamma, alpha_deg=0.0):
    """
    What to multiply the lift and drag from pressure by, without running the march.

    Below the design Mach number the fit is within 3% of the marched lift (rms,
    8% at worst) and 2% of the drag (6% at worst). Leaving the leakage out
    gives 8% and 12%. At and above it both are 1, where the runs scatter by 3%
    and 2% around that. Negative incidence was not run and counts as zero.

    The fit does not hold outside its runs. Further down it would even turn
    the lift negative. For a gap of 1.4, on a very narrow shape, it takes 10%
    too much off the lift.

    Returns
    -------
    tuple of float
        Lift and drag factors, 1 without leakage.

    Raises
    ------
    ValueError
        Below half the design Mach number, or if the vehicle is so narrow that
        the gap is larger than in any of the runs.
    """
    M_design = surface.flow_table.attrs["M"]
    if M < LOWEST_MACH * M_design * (1 - 1e-9):
        raise ValueError(f"the pressure lost around the leading edge is only known down to half the design Mach "
                         f"number, here Mach {LOWEST_MACH * M_design:g}, not at Mach {M:g}; analyze(..., "
                         "leakage=False) leaves it out")
    cone_angle, theta_s = surface.flow_table["Theta (radians)"].iloc[[0, -1]]
    lower = surface.grid
    length = lower[0, -1, 0] - lower[0, 0, 0]
    gap = (_shock_slope(M, gamma, cone_angle) - np.tan(theta_s)) * length / lower[:, 0, 2].max()
    if gap <= 0:
        return 1.0, 1.0
    if gap > LARGEST_GAP:
        raise ValueError(f"at Mach {M:g} the vehicle is too narrow for the estimate of the pressure lost around the "
                         "leading edge; use leakage_from_march(), or analyze(..., leakage=False) to leave it out")
    a = max(np.radians(alpha_deg), 0) / cone_angle
    return 1 - 0.134 * gap**2 - 0.478 * gap / (1 + gap) * a / (1 + a), 1 - 0.259 * gap


def smooth_blunt_waverider(surface, M_design, gamma, radius, n_edge=201, n_steps=60, n_arc=48):
    """
    The same sharp waverider with more, evenly spaced points along its leading edge, and that edge rounded.

    A surface from many cones is only rounded, so build it with that many points.
    """
    if surface.vertex is not None:
        return blunt_leading_edge(surface, radius, n_arc)
    x, y, z = surface.grid[:, 0].T
    theta_s = surface.flow_table["Theta (radians)"].iloc[-1]
    azimuth, r = np.arctan2(z, -y), np.hypot(y, z)
    curve = CubicSpline(azimuth, r)
    a = np.linspace(0, azimuth[-1], 2001)
    r = curve(a)
    points = np.column_stack([r / np.tan(theta_s), -r * np.cos(a), r * np.sin(a)])
    s = np.append(0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
    a = np.interp(np.linspace(0, s[-1], n_edge), s, a)
    r = curve(a)
    r[-1] = x[-1] * np.tan(theta_s)
    points = np.column_stack([r / np.tan(theta_s), -r * np.cos(a), r * np.sin(a)])
    return blunt_leading_edge(build_lower_surface(M_design, gamma, theta_s, points, n_steps), radius, n_arc)


def _start(surface, M, gamma, lowest):
    """Where the flow along the swept stagnation line has reached an axial Mach number of `lowest`."""
    along = np.gradient(surface.edge[:, surface.edge.shape[1] // 2], axis=0)
    sin2 = along[:, 0]**2 / np.sum(along**2, axis=1)
    axial = M * sin2 / np.sqrt(1 + 0.5 * (gamma - 1) * M**2 * (1 - sin2))
    if axial.max() < lowest:
        raise ValueError(f"the leading edge has too little sweep to march at Mach {M:g}")
    length = surface.grid[0, -1, 0] - surface.grid[0, 0, 0]
    return max(surface.edge[np.argmax(axial > lowest), :, 0].max(), surface.edge[0, :, 0].max() + 0.03 * length)


def _theory(surface, flow, M, gamma, alpha_deg, x_from, x_to):
    """Load on half of the vehicle between two stations as analyze() sees it, over freestream pressure; see _load()."""
    def share(grid):
        x = np.stack([grid[:-1, :-1, 0], grid[1:, :-1, 0], grid[:-1, 1:, 0], grid[1:, 1:, 0]])
        low, high = x.min(axis=0), x.max(axis=0)
        return np.clip((np.minimum(high, x_to) - np.maximum(low, x_from)) / np.maximum(high - low, 1e-12), 0, 1)

    condition = FlightCondition(M, 1.0, 220.0, gamma)
    area, centre, _ = _cells(surface.grid)
    area = area * -np.sign(area[..., 1:2].sum())
    p = flow.cell_conditions(surface.from_vertex(centre), condition, alpha_deg)[0]
    load = _load(((1 - p) * share(surface.grid))[..., None] * area, centre)
    top = upper_grid(surface)
    area, centre, _ = _cells(top)
    area = area * np.sign(area[..., 1:2].sum())
    p = flat_upper_surface(M, gamma, alpha_deg)["p_ratio"]
    load += _load((1 - p) * share(top)[..., None] * area, centre)
    area, Cp = _edge_cells(surface.edge, condition, alpha_deg)
    push = -0.5 * gamma * M**2 * Cp * share(surface.edge)
    return load + _load(push[..., None] * area, _cells(surface.edge)[1])


def marching_setup(surface, M, gamma, alpha_deg, start_mach=1.6):
    """The body for march(), where to start, and the depth of the grid."""
    nose, x_start = surface.grid[0, 0, 0], _start(surface, M, gamma, start_mach)
    body = Body(surface, x_start)
    slope = 1.6 / np.sqrt(M**2 - 1) + 0.12 + max(np.radians(alpha_deg) - 0.1, 0)
    gap = 0.02 * (body.x_end - nose)
    return body, x_start, lambda x: slope * (x - nose) + gap


def leakage_from_march(surface, flow, M, alpha_deg=0.0, n_out=30, start_mach=1.6, **options):
    """
    Marches the flow around a waverider and compares its lift and pressure drag with those of analyze().

    The nose, where the edge has little sweep, and a stretch behind it in
    which the flow settles are left out of both.

    Parameters
    ----------
    surface : LowerSurface
        From smooth_blunt_waverider().
    flow : OffDesignFlow
        Of the same waverider.
    M, alpha_deg : float
        Freestream Mach number and angle of attack.
    n_out : int
        Cells away from the body, and half of those around it. 30 is within 1% of 60.

    Returns
    -------
    dict
        "lift" and "drag", each the marched pressure force over that of
        analyze(); "shift", how much further aft the centre of pressure lies
        than in analyze(), over the length; "compared_from" (x where the comparison starts) and
        "march", the MarchResult.
    """
    gamma = flow.gamma
    body, x_start, depth = marching_setup(surface, M, gamma, alpha_deg, start_mach)
    result = march(body, M, x_start, body.x_end, np.radians(alpha_deg), gamma, n_out=n_out, n_around=2 * n_out,
                   depth=depth, **options)
    first = np.searchsorted(result.x, x_start + 0.1 * (body.x_end - surface.grid[0, 0, 0]))
    marched = np.append(result.force, result.moment[:, None], axis=1)
    marched = marched[-1] - marched[first]
    theory = _theory(surface, flow, M, gamma, alpha_deg, result.x[first], body.x_end)
    a = np.radians(alpha_deg)
    lift, drag = np.array([-np.sin(a), np.cos(a), 0, 0]), np.array([np.cos(a), np.sin(a), 0, 0])
    y = surface.edge[0, -1, 1]

    def centre_of_pressure(load):
        return (y * load[0] - load[3]) / load[1]
    shift = (centre_of_pressure(marched) - centre_of_pressure(theory)) / np.ptp(surface.grid[0, :, 0])
    return {"lift": marched @ lift / (theory @ lift), "drag": marched @ drag / (theory @ drag),
            "shift": shift, "compared_from": result.x[first], "march": result}
