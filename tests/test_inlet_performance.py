"""
Published values, each read from the document itself:

Kantrowitz and Donaldson, NACA ACR L5D20 (1945), ntrs.nasa.gov/citations/19930093667, figure 3.
Molder, STO-EN-AVT-195-07, sections 3 and 4.
Tucker, NACA TN 2337 (1951), ntrs.nasa.gov/citations/19930082973, table VII.
Ogawa, Molder and Boyce, J. Fluid Sci. Tech. 8 (2013) 186: Navier-Stokes solution of a full Mach 8
    Busemann inlet. Contraction 11.2, exit radius 0.1 m, 1197 Pa, 226.5 K, turbulent, adiabatic wall.
    Recovery is 0.97 without friction and 0.43 with it, and changes little when up to half the length
    is cut off. Molder (intechopen.com/chapters/66839, section 7.3) gives 42%, rising to 46% near 30%.
Xiao, Yue, Gong and Chang, AIAA 2008-2634, table 1: Mach 5.8 to 3 inlet with its front cut off.
Love, NACA TN 3601 (1955), ntrs.nasa.gov/citations/19930084278, equation (6): turbulent separation.
Kuehn, NASA Memo 1-21-59A (1959), ntrs.nasa.gov/citations/19980230682, figure 17: pressure ratios at
    which a shock just separates a turbulent boundary layer. Read off the plot, so good to about 0.1.

Two cases disagree. Molder's simulation started at Mach 3 with throat over entry area 0.510, although
the 0.526 limit in the same paper says it should not. starting_status() says it needs a starting aid.
Xiao's recovery of 0.806 for a 6 deg cut falls far below the trend of their other four. Ours is 0.89.
"""
import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

from hypyrider.aerodynamics import R_AIR, FlightCondition, viscosity
from hypyrider.busemann_inlet import design_busemann_inlet, shortened_wall
from hypyrider.inlet_performance import (
    _boundary_layer,
    _laminar_shape_factor,
    _mass_flux,
    _shape_factor,
    _uniform_exit,
    exit_shock_pressure_ratios,
    inlet_performance,
    separation_pressure_ratio,
    starting_limits,
    starting_status,
)


@pytest.mark.parametrize("contraction, fails, runs", [
    (1.095, 1.45, 1.54), (1.14, 1.66, 1.70), (1.185, 1.82, 1.90), (1.30, 2.33, 2.48)])
def test_kantrowitz_matches_nacas_wind_tunnel(contraction, fails, runs):
    """Diffusers of fixed contraction started between these Mach numbers, read off figure 3 with 0.02 to spare."""
    starts = brentq(lambda M: starting_limits(M)["kantrowitz"] - contraction, 1.01, 4)
    assert fails < starts < runs


def test_spillage_limit_matches_molder():
    assert 1 / starting_limits(3)["spillage"] == pytest.approx(0.526, abs=5e-4)


def test_starting_status():
    assert starting_status(1.3, 3) == "self-starts"
    assert starting_status(1.6, 3) == "starts with spillage"
    assert starting_status(1 / 0.398, 3) == "needs starting aid"  # stayed unstarted, Molder section 4
    assert starting_status(10, 8.33) == "needs starting aid"  # started only impulsively in Molder's gun tunnel
    assert starting_status(4.3, 3) == "unstarted"
    with pytest.raises(ValueError):
        starting_limits(0.8)


@pytest.mark.parametrize("M, H", [(1, 1.73364), (4, 8.3646), (5, 12.3079), (8, 29.2975), (10, 44.9212)])
def test_shape_factor_matches_tucker(M, H):
    """His tables assume a constant total temperature: recovery factor 1 and an adiabatic wall."""
    assert _shape_factor(M, 1 + 0.2 * M**2, 1.4, recovery_factor=1)[0] == pytest.approx(H, rel=3e-4)


def test_exit_state_matches_fanno_flow():
    """Friction taken off the stream thrust in a straight duct, against the closed-form 4 f L / D."""
    g, M, friction = 1.4, 3.0, 0.0
    while M > 2:
        thrust = 1 + g * M**2  # over p A
        T0 = 1.0
        mass_flow = g * M / np.sqrt(g * 287.05287 / (1 + 0.2 * M**2))  # over p A
        step = 1e-3  # 4 f dx / D
        M = _uniform_exit(thrust - step * g * M**2 / 2, mass_flow, T0, g)
        friction += step

    def fanno(M):
        return (1 - M**2) / (g * M**2) + (g + 1) / (2 * g) * np.log((g + 1) * M**2 / (2 + (g - 1) * M**2))

    assert friction == pytest.approx(fanno(3) - fanno(M), rel=5e-3)


@pytest.fixture(scope="module")
def ogawa_inlet():
    M_exit = brentq(lambda M: design_busemann_inlet(8, M).contraction_ratio - 11.2, 4, 5, xtol=1e-3)
    return design_busemann_inlet(8, M_exit, exit_radius=0.1)


def test_mach_8_inlet_against_navier_stokes(ogawa_inlet):
    condition = FlightCondition(M=8, p=1197, T=226.5)
    without = inlet_performance(ogawa_inlet, condition, friction=False)
    assert without["total_pressure_recovery"] == pytest.approx(0.97, abs=0.012)
    assert without["friction_drag"] == 0

    result = inlet_performance(ogawa_inlet, condition, adiabatic_wall=True)
    assert result["total_pressure_recovery"] == pytest.approx(0.43, abs=0.045)  # ours is 0.467
    assert result["starting"] == "needs starting aid"
    # One-dimensional continuity ties the recovery to the exit Mach number.
    assert result["total_pressure_recovery"] == pytest.approx(
        ogawa_inlet.contraction_ratio * _mass_flux(8, 1.4) / _mass_flux(result["exit_mach"], 1.4), rel=1e-3)


def test_grid_and_size():
    condition = FlightCondition.at_altitude(6, 25000)
    small = design_busemann_inlet(6, 3, exit_radius=0.1)
    coarse, fine = (inlet_performance(small, condition, n_cells=n)["total_pressure_recovery"] for n in (40, 100))
    assert coarse == pytest.approx(fine, abs=0.01)
    large = design_busemann_inlet(6, 3, exit_radius=1)
    assert coarse < inlet_performance(large, condition)["total_pressure_recovery"] < large.total_pressure_recovery


def test_friction_can_unstart_an_inlet():
    inlet = design_busemann_inlet(4, 1.5, exit_radius=0.15)
    condition = FlightCondition.at_altitude(4, 20000)
    assert inlet_performance(inlet, condition, friction=False)["starting"] == "needs starting aid"
    result = inlet_performance(inlet, condition)
    assert result["starting"] == "unstarted"
    assert np.isnan(result["exit_mach"])


def test_unsupported_inputs():
    inlet = design_busemann_inlet(6, 3)
    with pytest.raises(ValueError, match="Mach number"):
        inlet_performance(inlet, FlightCondition.at_altitude(5, 25000))
    with pytest.raises(ValueError, match="leave some"):
        shortened_wall(inlet, 180)
    with pytest.raises(ValueError, match="supersonic exit"):
        inlet_performance(design_busemann_inlet(1.7, 0.9), FlightCondition.at_altitude(1.7, 10000))


@pytest.mark.parametrize("cut, length, recovery", [
    (3, 0.7905, 0.937), (4, 0.7370, 0.924), (5, 0.6895, 0.907), (5.5, 0.6674, 0.896)])
def test_shortened_inlets_against_published_ones(cut, length, recovery):
    inlet = design_busemann_inlet(5.8, 3)
    result = inlet_performance(inlet, FlightCondition(M=5.8, p=3000, T=255), friction=False, truncation_deg=cut)
    assert result["length"] / inlet.length == pytest.approx(length, abs=1e-3)
    assert result["total_pressure_recovery"] == pytest.approx(recovery, abs=0.02)


def test_shortening_barely_changes_recovery_with_friction(ogawa_inlet):
    """As both papers found. The published inlets keep the same entrance radius, which this one nearly does."""
    condition = FlightCondition(M=8, p=1197, T=226.5)
    full, short = (inlet_performance(ogawa_inlet, condition, adiabatic_wall=True, truncation_deg=cut)
                   for cut in (0, 3.5))
    assert 1 - short["length"] / full["length"] == pytest.approx(0.3, abs=0.01)
    assert short["friction_drag"] < full["friction_drag"]
    gain = short["total_pressure_recovery"] - full["total_pressure_recovery"]
    assert 0 < gain < 0.05  # ours is 0.015, Molder's 0.04


def _flat_plate_similarity(M, wall_ratio, Pr=0.71, g=1.4):
    """
    Exact laminar flat plate with viscosity proportional to temperature: f''' + f f'' = 0 and
    T'' + Pr f T' = -Pr (g - 1) M^2 f''^2. Returns displacement over momentum thickness.
    """
    def rates(eta, y):
        f, u, shear, T, dT = y
        return [u, shear, -f * shear, dT, -Pr * f * dT - Pr * (g - 1) * M**2 * shear**2]

    def solve(dT):
        return solve_ivp(rates, (0, 10), [0, 0, 0.469600, wall_ratio, dT], rtol=1e-9, atol=1e-11, dense_output=True)

    # The energy equation is linear, so two shots are enough.
    a, b = solve(0).y[3, -1], solve(1).y[3, -1]
    flow = solve((1 - a) / (b - a)).sol
    displacement = quad(lambda eta: flow(eta)[3] - flow(eta)[1], 0, 10, limit=200)[0]
    return displacement / quad(lambda eta: flow(eta)[1] * (1 - flow(eta)[1]), 0, 10, limit=200)[0]


@pytest.mark.parametrize("M, wall_ratio", [(0.01, 1), (3, 1), (6, 1), (6, 4), (8, 11.8)])
def test_laminar_shape_factor_matches_exact_flat_plate(M, wall_ratio):
    assert _laminar_shape_factor(M, wall_ratio, 1.4) == pytest.approx(_flat_plate_similarity(M, wall_ratio), rel=0.09)


def test_laminar_layer_in_a_straight_duct_matches_blasius():
    """Nearly incompressible: displacement 1.7208 x / sqrt(Re) and mean friction 1.328 / sqrt(Re)."""
    M = 0.1
    condition = FlightCondition(M=M, p=1e5, T=300, transition_reynolds=np.inf)
    total = 1 + 0.2 * M**2
    x, r = np.linspace(0, 0.1, 400), np.full(400, 1.0)
    layer, drag, _, separates = _boundary_layer(x, r, np.full(400, 1e5), 1e5 * total**3.5, 300 * total, condition, True)
    U, density = M * np.sqrt(1.4 * R_AIR * 300), 1e5 / (R_AIR * 300)
    Re = density * U * 0.1 / viscosity(300)
    assert layer[-1] == pytest.approx(1.7208 * 0.1 / np.sqrt(Re), rel=0.01)
    assert drag == pytest.approx(1.328 / np.sqrt(Re) * density * U**2 / 2 * 2 * np.pi * 0.1, rel=0.01)
    assert not separates


def test_transition_moves_results_between_laminar_and_turbulent():
    inlet = design_busemann_inlet(7, 3, exit_radius=0.1)
    results = [inlet_performance(inlet, FlightCondition.at_altitude(7, 28000, transition_reynolds=transition))
               for transition in (0, 2e6, np.inf)]
    turbulent, mixed, laminar = (result["total_pressure_recovery"] for result in results)
    assert turbulent < mixed < laminar < inlet.total_pressure_recovery
    assert results[2]["separation"] == "likely"  # a layer that stays laminar cannot follow this compression


@pytest.mark.parametrize("M, measured", [(2.4, 2.7), (2.93, 3.2), (3.0, 3.65), (3.85, 4.0)])
def test_separation_limit_is_below_measured_ones(M, measured):
    """The lowest pressure ratio that separated the layer at each Mach number. Love's limit is on the safe side."""
    assert 0.7 * measured < separation_pressure_ratio(M) < measured


def test_exit_shock_pressures_and_separation():
    inlet = design_busemann_inlet(8, 4.5, exit_radius=0.1)
    single, reflected = exit_shock_pressure_ratios(inlet)
    ahead = inlet.flow_table["P/P0"].iloc[0] * (1 + 0.2 * 8**2) ** 3.5
    assert single * ahead == pytest.approx(inlet.pressure_ratio, rel=1e-3)
    assert reflected > single
    for M1, M_exit, risk in ((8, 4.5, "unlikely"), (7, 3, "possible"), (4, 1.5, "likely")):
        case = design_busemann_inlet(M1, M_exit, exit_radius=0.1)
        assert inlet_performance(case, FlightCondition.at_altitude(M1, 25000))["separation"] == risk
