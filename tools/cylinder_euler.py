"""
Where the fit in hypyrider.aerodynamics.cylinder_pressure() comes from.

Solves the Euler equations for a perfect gas (gamma = 1.4) over the front of a
cylinder: second-order finite volumes with an HLLE flux on a grid between the
cylinder and just outside the bow shock, marched to a steady state. Then it
fits the difference from modified Newtonian pressure.

    python tools/cylinder_euler.py

takes about ten minutes. Not part of the package.
"""
import numpy as np
from scipy.optimize import brentq

from hypyrider.aerodynamics import stagnation_pressure_coefficient

G = 1.4
MACH_NUMBERS = (2.0, 2.5, 3.0, 4.0, 6.0, 10.0)
EVEN = np.array([1, 1, -1, 1.0])[:, None, None]  # reflection in the symmetry plane


def outer_boundary(M, angles):
    """25% further out than Billig's correlation for the bow shock, on a cylinder of radius 1."""
    standoff, nose = 0.386 * np.exp(4.67 / M**2), 1.386 * np.exp(1.8 / (M - 1)**0.75)
    tan = np.tan(np.arcsin(1 / M))

    def shock_x(y):
        return 1 + standoff - nose / tan**2 * (np.sqrt(1 + (y * tan / nose)**2) - 1)
    shock = [brentq(lambda r, a=a: r * np.cos(a) - shock_x(r * np.sin(a)), 0.5, 60) for a in angles]
    return 1 + 1.25 * (np.array(shock) - 1)


def conserved(W):
    return np.array([W[0], W[0] * W[1], W[0] * W[2], W[3] / (G - 1) + 0.5 * W[0] * (W[1]**2 + W[2]**2)])


def primitive(U):
    u, v = U[1] / U[0], U[2] / U[0]
    return np.array([U[0], u, v, np.maximum((G - 1) * (U[3] - 0.5 * U[0] * (u**2 + v**2)), 1e-3)])


def hlle(left, right, face_x, face_y):
    size = np.hypot(face_x, face_y) + 1e-300
    nx, ny = face_x / size, face_y / size

    def side(W):
        q, U = W[1] * nx + W[2] * ny, conserved(W)
        flux = np.array([U[0] * q, U[1] * q + W[3] * nx, U[2] * q + W[3] * ny, (U[3] + W[3]) * q])
        return q, U, flux, np.sqrt(G * W[3] / W[0]), (U[3] + W[3]) / W[0], np.sqrt(W[0])

    qL, UL, FL, aL, HL, wL = side(left)
    qR, UR, FR, aR, HR, wR = side(right)
    u, v, H = ((wL * a + wR * b) / (wL + wR) for a, b in ((left[1], right[1]), (left[2], right[2]), (HL, HR)))
    a = np.sqrt(np.maximum((G - 1) * (H - 0.5 * (u**2 + v**2)), 1e-6))
    q = u * nx + v * ny
    slow = np.minimum(np.minimum(qL - aL, q - a), 0)
    fast = np.maximum(np.maximum(qR + aR, q + a), 0)
    return size * (fast * FL - slow * FR + slow * fast * (UR - UL)) / (fast - slow)


def face_states(W, axis, second_order):
    """Van Leer-limited states on both sides of the inner faces; W has two ghost cells at each end."""
    W = np.moveaxis(W, axis, 1)
    step = np.diff(W, axis=1)
    before, after = step[:, :-1], step[:, 1:]
    same = before * after > 0
    slope = second_order * np.where(same, 2 * before * after / np.where(same, before + after, 1), 0)
    left, right = W[:, 1:-2] + 0.5 * slope[:, :-1], W[:, 2:-1] - 0.5 * slope[:, 1:]
    return np.moveaxis(left, 1, axis), np.moveaxis(right, 1, axis)


def solve(M, n_radial=48, n_around=72, steps=20000):
    """Angles from the stagnation line (radians) and the pressure there over the stagnation pressure."""
    angles = np.radians(np.linspace(0, 100, n_around + 1))
    middle = 0.5 * (angles[1:] + angles[:-1])
    radius = 1 + (outer_boundary(M, angles) - 1) * np.linspace(0, 1, n_radial + 1)[:, None]
    X, Y = -radius * np.cos(angles), radius * np.sin(angles)
    ix, iy = np.diff(Y, axis=1), -np.diff(X, axis=1)  # faces that point away from the cylinder
    jx, jy = -np.diff(Y, axis=0), np.diff(X, axis=0)  # faces that point around it
    flip = np.sign(jx * np.sin(angles) + jy * np.cos(angles))
    jx, jy = jx * flip, jy * flip
    flip = np.sign(-ix * np.cos(middle) + iy * np.sin(middle))
    ix, iy = ix * flip, iy * flip
    area = 0.5 * np.abs((X[1:, 1:] - X[:-1, :-1]) * (Y[1:, :-1] - Y[:-1, 1:])
                        - (X[1:, :-1] - X[:-1, 1:]) * (Y[1:, 1:] - Y[:-1, :-1]))
    size = area / np.maximum(np.hypot(ix, iy)[1:], np.hypot(jx, jy)[:, 1:])
    freestream = np.array([1, M * np.sqrt(G), 0, 1.0])[:, None, None]
    W = np.broadcast_to(freestream, (4, n_radial, n_around)).copy()
    W[:, :3 * n_radial // 4] *= np.array([4, 0.2, 1, M**2])[:, None, None]
    nx, ny = -np.cos(middle), np.sin(middle)

    def mirror(cells):
        q = 2 * (cells[1] * nx + cells[2] * ny)
        return np.array([cells[0], cells[1] - q * nx, cells[2] - q * ny, cells[3]])

    def rate(U, second_order):
        W = primitive(U)
        radial = np.concatenate([mirror(W[:, 1:2]), mirror(W[:, :1]), W,
                                 np.broadcast_to(freestream, (4, 2, n_around))], axis=1)
        around = np.concatenate([EVEN * W[:, :, 1:2], EVEN * W[:, :, :1], W, W[:, :, -1:], W[:, :, -1:]], axis=2)
        Fi = hlle(*face_states(radial, 1, second_order), ix, iy)
        Fj = hlle(*face_states(around, 2, second_order), jx, jy)
        wall = 1.5 * W[3, 0] - 0.5 * W[3, 1]
        Fi[:, 0] = [0 * wall, wall * ix[0], wall * iy[0], 0 * wall]
        speed = np.abs(W[1]) + np.abs(W[2]) + 1.5 * np.sqrt(G * W[3] / W[0])
        return -(np.diff(Fi, axis=1) + np.diff(Fj, axis=2)) / area, 0.4 * size / speed, wall

    U, last = conserved(W), 0
    for step in range(steps):
        first, dt, wall = rate(U, step > 800)
        half = U + dt * first
        U = 0.5 * (U + half + dt * rate(half, step > 800)[0])
        if step > 1500 and step % 500 == 0:
            if np.abs(wall - last).max() < 2e-4 * wall.max():
                break
            last = wall
    return middle, wall / (1 + 0.5 * G * M**2 * stagnation_pressure_coefficient(M))


if __name__ == "__main__":
    rows, extra = [], []
    for M in MACH_NUMBERS:
        phi, ratio = solve(M)
        floor = 1 / (1 + 0.5 * G * M**2 * stagnation_pressure_coefficient(M))
        # Close to the axis the captured shock can wobble, and the term vanishes there anyway
        keep = (phi > np.radians(20)) & (phi < np.radians(90))
        phi, ratio = phi[keep], ratio[keep]
        extra.append((ratio - floor) / (1 - floor) - np.cos(phi)**2)
        rows.append(np.sin(phi)[:, None]**4 * np.column_stack([np.ones_like(phi), np.cos(phi),
                                                              np.full_like(phi, floor), floor * np.cos(phi)]))
        print(f"Mach {M:g}: pressure ratio at 30, 45, 60, 75 deg", np.interp(np.radians([30, 45, 60, 75]), phi, ratio))
    fit = np.linalg.lstsq(np.concatenate(rows), np.concatenate(extra), rcond=None)[0]
    print("fit:", fit.round(3), "largest error", np.abs(np.concatenate(rows) @ fit - np.concatenate(extra)).max())
