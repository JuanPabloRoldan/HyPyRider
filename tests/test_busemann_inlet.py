"""
Published values, each read from the document itself:

NASA-GRC: Otto, Trefny and Slater, "Inward-Turning Streamline-Traced Inlet Design Method for
    Low-Boom, Low-Drag Applications", ntrs.nasa.gov/citations/20150018270, figures 11 and 15.
Molder: "The Busemann Air Intake for Hypersonic Speeds", intechopen.com/chapters/66839,
    section 1.3, figure 6 caption and section 5.

Published values that disagree with this solver, and so are not tested:

- Mach 4 to 1.5: recovery 0.9192 from a design code and 0.9435 from inviscid CFD, NASA/TM-20240008586
  table G-3. This solver gives 0.960. The reason is unknown.
- Mach 5.8 to 3: recovery 0.964, Xiao et al., AIAA 2008-2634, table 1. The method is not stated. This
  solver gives 0.978.
- Mach 8 to 5.3: inviscid recovery 0.97, Molder section 6. This solver gives 0.993.
- Mach 8.33 to 4.8: pressure ratio 26.8, Molder section 1.3. This solver gives 29.9, which is what the
  recovery of 0.983 quoted with it implies at gamma 1.4.

test_simulated_flow runs the first two with a separate method, which supports this solver.
"""
import numpy as np
import pytest

from hypyrider.busemann_inlet import _integrate_upstream, ahead_of_exit_shock, design_busemann_inlet
from hypyrider.isentropic_relations_solver import IsentropicRelationsSolver
from hypyrider.oblique_shock_solver import ObliqueShockSolver
from hypyrider.taylor_maccoll_solver import TaylorMaccollSolver

CASES = [(4, 1.5, 1.4), (7, 3, 1.4), (10, 4, 1.2), (1.7, 0.9, 1.4)]


@pytest.mark.parametrize("M_exit, shock_deg, M_ahead, turn_deg, M_b, turn_b_deg", [
    (0.8, 74.549, 1.351, 5.455, 1.635, 1.747),
    (0.9, 67.480, 1.272, 5.709, 1.634, 1.790),
])
def test_nasa_flowfields(M_exit, shock_deg, M_ahead, turn_deg, M_b, turn_b_deg):
    """Flow ahead of the exit shock (station y) and at the 137.408 deg ray (station b), to every printed digit."""
    shock_angle = np.radians(shock_deg)
    M, turn, _ = ahead_of_exit_shock(M_exit, shock_angle)
    assert M == pytest.approx(M_ahead, abs=6e-4)
    assert np.degrees(turn) == pytest.approx(turn_deg, abs=6e-4)

    flow = _integrate_upstream(M_exit, shock_angle, 1.4)
    s = np.linspace(0, flow.t[-1], 10000)
    theta, V_r, V_theta = flow.sol(np.interp(np.radians(137.408), flow.sol(s)[0], s))
    assert TaylorMaccollSolver().calculate_Mach_from_components(V_r, V_theta) == pytest.approx(M_b, abs=6e-4)
    assert -np.degrees(theta + np.arctan2(V_theta, V_r)) == pytest.approx(turn_b_deg, abs=6e-4)


@pytest.mark.parametrize("M1, M_exit, recovery, rounding", [
    (8.33, 4.8, 0.983, 0.001),
    (5.22, 1.93, 0.94, 0.005),
    (7, 3, 0.95, 0.005),
])
def test_molder_recoveries(M1, M_exit, recovery, rounding):
    assert design_busemann_inlet(M1, M_exit).total_pressure_recovery == pytest.approx(recovery, abs=rounding)


@pytest.mark.parametrize("M1, M_exit, gamma", CASES)
def test_boundary_conditions(M1, M_exit, gamma):
    inlet = design_busemann_inlet(M1, M_exit, gamma, exit_radius=0.3)
    leading_edge = inlet.flow_table.iloc[-1]
    theta = leading_edge["Theta (radians)"]
    assert leading_edge["Mach"] == pytest.approx(M1, rel=1e-8)
    assert theta == pytest.approx(np.pi - np.arcsin(1 / M1), abs=1e-5)
    assert theta + np.arctan2(leading_edge["V_theta"], leading_edge["V_r"]) == pytest.approx(0, abs=1e-6)
    assert inlet.contour[0, 1] == pytest.approx(0.3)

    # The repo's own shock solver takes the flow ahead of the shock to the exit state.
    M, turn, recovery = ahead_of_exit_shock(M_exit, inlet.shock_angle, gamma)
    shock = ObliqueShockSolver(gamma).calculate_post_shock_conditions(M, inlet.shock_angle + turn)
    p_p0 = [IsentropicRelationsSolver(gamma).isentropic_relations(m)["Static Pressure Ratio (p/p0)"]
            for m in (M, M_exit)]
    assert shock["M2"] == pytest.approx(M_exit)
    assert shock["delta"] == pytest.approx(turn)
    assert shock["P2_P1"] * p_p0[0] / p_p0[1] == pytest.approx(recovery)


@pytest.mark.parametrize("M1, M_exit, gamma", CASES)
def test_conservation(M1, M_exit, gamma):
    """The wall and the exit state each conserve mass and axial momentum with the freestream."""
    inlet = design_busemann_inlet(M1, M_exit, gamma, n_points=2000)

    # Mass flow per area over p0/sqrt(T0), from one-dimensional theory
    def mass_flux(M):
        return M * (1 + (gamma - 1) / 2 * M**2) ** (-(gamma + 1) / (2 * (gamma - 1)))

    contraction = inlet.total_pressure_recovery * mass_flux(M_exit) / mass_flux(M1)
    assert inlet.contraction_ratio == pytest.approx(contraction, rel=1e-3)

    # Stream thrust in units of freestream pressure and exit area
    area = (inlet.contour[:, 1] / inlet.contour[0, 1]) ** 2
    pressure = inlet.flow_table["P/P0"] / inlet.flow_table["P/P0"].iloc[-1]
    thrust_in = area[-1] * (1 + gamma * M1**2)
    thrust_out = inlet.pressure_ratio * (1 + gamma * M_exit**2)
    assert thrust_in - thrust_out == pytest.approx(np.trapezoid(pressure, area), rel=1e-3)


def test_wall_is_a_streamline():
    inlet = design_busemann_inlet(6, 2.5, n_points=2000)
    theta, V_r, V_theta = (inlet.flow_table[c].values for c in ("Theta (radians)", "V_r", "V_theta"))
    x, r = inlet.contour.T
    flow_angle = theta + np.arctan2(V_theta, V_r)
    np.testing.assert_allclose(np.gradient(r, x)[1:-1], np.tan(flow_angle)[1:-1], atol=1e-4)


def simulate_duct(inlet, x_end, n_cells):
    """
    Steady axisymmetric Euler flow through the inlet's wall, by a second-order finite-volume
    march in x (HLL flux). It knows the wall and the freestream, and nothing about rays or
    the exit shock. Freestream density and sound speed are 1, gamma is 1.4.

    Returns the wall pressure over freestream total pressure at each x, and the mass-averaged
    Mach number and total pressure recovery at x_end.
    """
    g = inlet.gamma
    x_wall, r_wall = inlet.contour[::-1].T
    H = 1 / (g - 1) + inlet.M1**2 / 2
    eta = np.linspace(0, 1, n_cells + 1)
    p0 = (1 + (g - 1) / 2 * inlet.M1**2) ** (g / (g - 1)) / g

    def wall(x):
        return np.interp(x, x_wall, r_wall)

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

    x, wall_x, wall_p = x_wall[0], [], []
    freestream = np.array([np.ones(n_cells), np.full(n_cells, inlet.M1), np.zeros(n_cells), np.full(n_cells, 1 / g)])
    U = fluxes(freestream)[0] * areas(wall(x))
    corner = x_wall[-1]
    while x < x_end - 1e-9:
        radius = wall(x)
        fastest = rates(U, radius, 0)[2]
        stop = corner if x < corner - 1e-9 else x_end
        dx = min(0.4 * radius / n_cells / fastest, stop - x)
        after = wall(x + dx)
        wall_slope = (after - radius) / dx
        dU, w, _ = rates(U, radius, wall_slope)
        wall_x.append(x)
        wall_p.append(w[3, -1] / p0)
        first = U + dx * dU
        U = (U + first + dx * rates(first, after, wall_slope)[0]) / 2
        x += dx

    rho, u, v, p = primitive(U / areas(wall(x)))
    M = np.sqrt((u**2 + v**2) * rho / (g * p))
    recovery = p * (1 + (g - 1) / 2 * M**2) ** (g / (g - 1)) / p0
    return np.array(wall_x), np.array(wall_p), np.average(M, weights=U[0]), np.average(recovery, weights=U[0])


@pytest.mark.parametrize("M1, M_exit", [(4, 1.5), (5.8, 3)])
def test_simulated_flow(M1, M_exit):
    """Freestream sent through the finished wall must come out as designed, past the reflected waves' first radii."""
    inlet = design_busemann_inlet(M1, M_exit, n_points=1000)
    corner = inlet.contour[0, 0]
    x, wall_pressure, M, recovery = simulate_duct(inlet, corner + 2, n_cells=100)
    assert M == pytest.approx(M_exit, rel=0.01)
    assert recovery == pytest.approx(inlet.total_pressure_recovery, abs=0.007)
    # The simulation smears the exit shock over a few of its 0.01-wide cells.
    ahead = x < corner - 0.05 / np.tan(inlet.shock_angle)
    designed = np.interp(x[ahead], inlet.contour[::-1, 0], inlet.flow_table["P/P0"].values[::-1])
    np.testing.assert_allclose(wall_pressure[ahead], designed, rtol=0.03)


@pytest.mark.parametrize("M1, M_exit", [(0.9, 0.5), (3, 3), (60, 5), (1.1, 0.9), (5, 0.3)])
def test_impossible_inlets_are_rejected(M1, M_exit):
    with pytest.raises(ValueError):
        design_busemann_inlet(M1, M_exit)
