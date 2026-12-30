"""
Published values, each read from the document itself:

NASA-GRC: Otto, Trefny and Slater, "Inward-Turning Streamline-Traced Inlet Design Method for
    Low-Boom, Low-Drag Applications", ntrs.nasa.gov/citations/20150018270, figures 11 and 15.
Molder: "The Busemann Air Intake for Hypersonic Speeds", intechopen.com/chapters/66839,
    section 1.3, figure 6 caption and section 5.

Published values that disagree with this solver, and so are not tested:

- Mach 4 to 1.5: recovery 0.9192 from a design code and 0.9435 from inviscid CFD, with exit Mach 1.534,
  NASA/TM-20240008586 table G-3. This solver gives 0.960. The table's areas make a contraction of 8.377,
  not the 8.752 this flow needs. test_nasa_mach_4_cfd uses their contraction and comes close to the CFD.
- Mach 5.8 to 3: recovery 0.964, Xiao et al., AIAA 2008-2634, table 1. This solver gives 0.978. Their
  wall is the same (see test_shortened_inlets_against_published_ones), and all their recoveries are 1 to 2
  points below ours. Numerical loss in their simulation would do that, but they do not say.
- Mach 8 to 5.3: inviscid recovery 0.97, Molder section 6. This solver gives 0.993. That recovery fits a
  different inlet, with contraction 11.2: see test_inlet_performance.py.
- Mach 8.33 to 4.8: pressure ratio 26.8, Molder section 1.3. This solver gives 29.9, which is what the
  recovery of 0.983 quoted with it implies at gamma 1.4.

test_simulated_flow runs the first two with a separate method, which supports this solver.
"""
import numpy as np
import pytest

from hypyrider.busemann_inlet import _integrate_upstream, ahead_of_exit_shock, design_busemann_inlet
from hypyrider.duct_march import march_duct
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


@pytest.mark.parametrize("M1, M_exit", [(4, 1.5), (5.8, 3)])
def test_simulated_flow(M1, M_exit):
    """Freestream sent through the finished wall must come out as designed, past the reflected waves' first radii."""
    inlet = design_busemann_inlet(M1, M_exit, n_points=1000)
    corner = inlet.contour[0, 0]
    x, wall_pressure, M, recovery = march_duct(*inlet.contour[::-1].T, M1, x_end=corner + 2)
    assert M == pytest.approx(M_exit, rel=0.01)
    assert recovery == pytest.approx(inlet.total_pressure_recovery, abs=0.007)
    # The simulation smears the exit shock over a few of its 0.01-wide cells.
    ahead = x < corner - 0.05 / np.tan(inlet.shock_angle)
    designed = np.interp(x[ahead], inlet.contour[::-1, 0], inlet.flow_table["P/P0"].values[::-1])
    np.testing.assert_allclose(wall_pressure[ahead], designed, rtol=0.03)


def test_nasa_mach_4_cfd():
    """
    NASA/TM-20240008586 table G-3, inviscid CFD: exit Mach 1.534, recovery 0.9435. The capture area is
    6.5793 ft2 and the exit diameter 1 ft. The wall here is ours, stretched to that contraction.
    """
    x, r = design_busemann_inlet(4, 1.5, n_points=1000).contour[::-1].T
    throat = r[0] / np.sqrt(6.5793 / (np.pi / 4))
    r = r[0] - (r[0] - r) * (r[0] - throat) / (r[0] - r[-1])
    _, _, M, recovery = march_duct(x, r, 4, x_end=x[-1] + 4)
    assert M == pytest.approx(1.534, rel=0.012)
    assert recovery == pytest.approx(0.9435, abs=0.005)


@pytest.mark.parametrize("M1, M_exit", [(0.9, 0.5), (3, 3), (60, 5), (1.1, 0.9), (5, 0.3)])
def test_impossible_inlets_are_rejected(M1, M_exit):
    with pytest.raises(ValueError):
        design_busemann_inlet(M1, M_exit)
