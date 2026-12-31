"""
Blunt leading edges.

The sharp edge is cut back and replaced by a circular cylinder that touches
the upper and lower surfaces, so the vehicle gets slightly shorter and
narrower. The length lost is about 2 R / tan(angle between the surfaces), some
20 radii for a typical waverider.

The rest of the lower surface keeps its sharp-edge flow. That needs a radius
much smaller than the vehicle is thick. The pressure that spills around the
edge is in hypyrider.leakage.
"""
import numpy as np

from hypyrider.waverider_geometry import LowerSurface, follow_streamlines


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _dot(a, b):
    return np.sum(a * b, axis=-1, keepdims=True)


def _tangents(points):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return _unit(np.gradient(points, s, axis=0, edge_order=2))


def _sections(points, tangents, radius, flow_table, n_arc, vertex):
    """
    The cylinder at each leading-edge point, cut by the plane that holds the
    cone axis and that point. Its ends lie on the streamline and on the
    freestream line through the point, so it joins both surfaces exactly.

    Returns (n, n_arc + 1, 3) points from the lower to the upper surface.
    """
    axis = np.array([1.0, 0, 0])
    radius = radius[:, None]
    plane = _unit(np.cross(axis, points - vertex))
    upper = _unit(axis - _dot(tangents, axis) * tangents)

    # Direction of the lower surface: the chord from the sharp edge to the
    # point of contact, which depends on the direction. This settles quickly.
    end = follow_streamlines(flow_table, points, points[:, 0] + 1e-3 * (points - vertex)[:, 0], 1, vertex)[:, -1]
    for _ in range(4):
        chord = _unit(end - points)
        lower = _unit(chord - _dot(chord, tangents) * tangents)
        half_wedge = 0.5 * np.arccos(np.clip(_dot(upper, lower), -1, 1))
        setback = radius / np.tan(half_wedge) / _dot(chord, lower)
        end = follow_streamlines(flow_table, points, points[:, 0] + (setback * chord)[:, 0], 4, vertex)[:, -1]

    bisector = _unit(upper + lower)
    centre = points + bisector * radius / np.sin(half_wedge)
    psi = np.linspace(-1, 1, n_arc + 1)[None, :, None] * (0.5 * np.pi - half_wedge)[:, None]
    arc = (centre[:, None] + radius[:, None]
           * (np.sin(psi) * _unit(upper - lower)[:, None] - np.cos(psi) * bisector[:, None]))
    slide = -_dot(arc - points[:, None], plane[:, None]) / _dot(tangents, plane)[:, None]
    arc = arc + slide * tangents[:, None]
    arc[:, 0] = end
    return arc


def blunt_leading_edge(surface, radius, n_arc=16):
    """
    Rounds the leading edge of a sharp lower surface.

    Parameters
    ----------
    surface : LowerSurface
        Sharp, from the centreline to the wingtip.
    radius : float or array of float
        Radius of the edge, in the unit of the surface, measured in the plane
        normal to it. An array gives one value per leading-edge point.
    n_arc : int
        Cells around the edge.

    Returns
    -------
    LowerSurface
        With the grid starting where the cylinder ends, and the cylinder in
        .edge. The wing is cut off flat, along the freestream, where it
        becomes too thin to hold the radius.

    Raises
    ------
    ValueError
        If the vehicle is too thin for the radius at the centreline.
    """
    if surface.upper is not None:
        raise ValueError("round the leading edge first, then add the expansion surface behind it")
    points = surface.grid[:, 0]
    x_base = surface.grid[0, -1, 0]
    n_steps = surface.grid.shape[1] - 1
    radius = np.broadcast_to(np.asarray(radius, dtype=float), len(points)).copy()
    if np.any(radius <= 0):
        raise ValueError("the edge radius must be positive")
    tangents = _tangents(points)

    vertex = np.zeros_like(points) if surface.vertex is None else surface.vertex

    def sections(p, t, r, v):
        arc = _sections(p, t, r, surface.flow_table, n_arc, v)
        return arc, x_base - arc[:, [0, -1], 0].max(axis=1)

    edge, room = sections(points, tangents, radius, vertex)
    if room[0] <= 0:
        raise ValueError(f"an edge radius of {radius[0]:g} does not fit: the vehicle is too thin at the centreline")
    if np.any(room <= 0):
        # The new tip lies between the last section that fits and the next.
        i = int(np.argmax(room <= 0)) - 1
        polar = np.array([[np.hypot(y, z), np.arctan2(z, y)] for _, y, z in points[i:i + 2] - vertex[i]])
        low, width, tip, tip_radius = 0.0, 1.0, edge[:0], radius[:0]
        for _ in range(2):  # finds it to 1/256 of the gap
            f = low + width * np.arange(1, 17)[:, None] / 16
            r, azimuth = (polar[0] + f * (polar[1] - polar[0])).T
            x = (points[i, 0] - vertex[i, 0]) * r / polar[0, 0]  # stays on the shock cone
            radii = radius[i] + f[:, 0] * (radius[i + 1] - radius[i])
            arcs, space = sections(np.column_stack([x, r * np.cos(azimuth), r * np.sin(azimuth)]) + vertex[i],
                                   _unit(tangents[i] + f * (tangents[i + 1] - tangents[i])), radii, vertex[i])
            fits = int(np.argmax(space <= 0))
            if fits:
                low, tip, tip_radius = f[fits - 1, 0], arcs[fits - 1:fits], radii[fits - 1:fits]
            width /= 16
        edge = np.concatenate([edge[:i + 1], tip])
        radius = np.concatenate([radius[:i + 1], tip_radius])

        vertex = np.concatenate([vertex[:i + 1], vertex[i:i + 1]])[:len(edge)]

    grid = follow_streamlines(surface.flow_table, edge[:, 0], x_base, n_steps, vertex)
    return LowerSurface(grid, surface.flow_table, edge, radius, vertex=None if surface.vertex is None else vertex)
