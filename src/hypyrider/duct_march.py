"""
Steady axisymmetric Euler flow through a duct, for supersonic flow only.

A second-order finite-volume march in x on cells that follow the wall, with the HLL
flux and minmod slopes. Shocks appear on their own and are smeared over a few cells.
"""
import numpy as np


class SubsonicFlowError(RuntimeError):
    """The march broke down: the duct is too narrow for the flow to stay supersonic."""


def march_duct(wall_x, wall_r, M1, gamma=1.4, x_end=None, n_cells=100):
    """
    Marches the freestream through a duct.

    Parameters
    ----------
    wall_x, wall_r : array of float
        The wall, in the flow direction. The first point is the leading edge.
    M1 : float
        Mach number of the uniform flow entering along x.
    x_end : float
        Where to stop, by default the wall's last point. Beyond that point the duct is straight.
    n_cells : int
        Cells between the axis and the wall.

    Returns
    -------
    tuple
        x of each step, the wall pressure there over freestream total pressure, and the
        mass-averaged Mach number and total pressure recovery at x_end.

    Raises
    ------
    SubsonicFlowError
    """
    g = gamma
    corner = wall_x[-1]
    x_end = corner if x_end is None else x_end
    H = 1 / (g - 1) + M1**2 / 2  # freestream density and sound speed are 1
    eta = np.linspace(0, 1, n_cells + 1)
    p0 = (1 + (g - 1) / 2 * M1**2) ** (g / (g - 1)) / g

    def wall(x):
        return np.interp(x, wall_x, wall_r)

    def areas(radius):
        return np.diff((eta * radius) ** 2) / 2

    def primitive(F):
        m, thrust, q = F
        h = H - (q / m) ** 2 / 2
        a, c = m * (g + 1) / (2 * g), (g - 1) / g * m * h
        u = (thrust + np.sqrt(np.maximum(thrust**2 - 4 * a * c, 0))) / (2 * a)
        return np.array([m / u, u, q / m, thrust - m * u])

    def fluxes(w):
        rho, u, v, p = w
        return np.array([rho * u, rho * u**2 + p, rho * u * v]), np.array([rho * v, rho * u * v, rho * v**2 + p])

    def wave_slopes(w):
        rho, u, v, p = w
        a2 = g * p / rho
        root = np.sqrt(a2 * np.maximum(u**2 + v**2 - a2, 1e-6 * a2))
        axial = np.maximum(u**2 - a2, 1e-3 * a2)
        return (u * v - root) / axial, (u * v + root) / axial

    def rates(U, radius, wall_slope):
        w = primitive(U / areas(radius))
        back, ahead = w[:, 1:-1] - w[:, :-2], w[:, 2:] - w[:, 1:-1]
        jump = np.zeros_like(w)
        jump[:, 1:-1] = np.where(back * ahead > 0, np.where(abs(back) < abs(ahead), back, ahead), 0)
        inner = np.concatenate([w[:, :1], w + jump / 2], axis=1)
        outer = np.concatenate([w - jump / 2, w[:, -1:]], axis=1)
        inner[:, 0] = outer[:, 0] * [1, 1, -1, 1]
        rho, u, v, p = inner[:, -1]
        t = np.arctan(wall_slope)
        normal = v * np.cos(t) - u * np.sin(t)
        outer[:, -1] = [rho, u + 2 * normal * np.sin(t), v - 2 * normal * np.cos(t), p]

        slope = eta * wall_slope
        (Fi, Gi), (Fo, Go) = fluxes(inner), fluxes(outer)
        Gi, Go = Gi - slope * Fi, Go - slope * Fo
        (i1, i2), (o1, o2) = wave_slopes(inner), wave_slopes(outer)
        low = np.minimum(np.minimum(i1, o1) - slope, 0)
        high = np.maximum(np.maximum(i2, o2) - slope, 0)
        G = (high * Gi - low * Go + low * high * (Fo - Fi)) / (high - low)
        dU = -np.diff(eta * radius * G, axis=1)
        dU[2] += w[3] * np.diff(eta * radius)
        return dU, w, max(-low.min(), high.max())

    x, steps, wall_p = wall_x[0], [], []
    freestream = np.array([np.ones(n_cells), np.full(n_cells, M1), np.zeros(n_cells), np.full(n_cells, 1 / g)])
    U = fluxes(freestream)[0] * areas(wall(x))
    tiny = 1e-9 * (corner - wall_x[0])
    while x < x_end - tiny:
        radius = wall(x)
        fastest = rates(U, radius, 0)[2]
        stop = corner if x < corner - tiny else x_end
        dx = min(0.4 * radius / n_cells / fastest, stop - x)
        after = wall(x + dx)
        wall_slope = (after - radius) / dx
        dU, w, _ = rates(U, radius, wall_slope)
        steps.append(x)
        wall_p.append(w[3, -1] / p0)
        first = U + dx * dU
        U = (U + first + dx * rates(first, after, wall_slope)[0]) / 2
        x += dx
        if not (np.isfinite(U).all() and w[3].min() > 0):
            raise SubsonicFlowError(f"no supersonic flow past x = {x:.4g}")

    rho, u, v, p = primitive(U / areas(wall(x)))
    M = np.sqrt((u**2 + v**2) * rho / (g * p))
    recovery = p * (1 + (g - 1) / 2 * M**2) ** (g / (g - 1)) / p0
    return np.array(steps), np.array(wall_p), np.average(M, weights=U[0]), np.average(recovery, weights=U[0])
