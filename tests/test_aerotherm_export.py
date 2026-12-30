import json
from pathlib import Path

import aerotherm  # the pinned validator in interface/
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import solve_ivp
from test_heating import BTU_FT2_S, flux

from hypyrider.aerodynamics import FlightCondition
from hypyrider.aerotherm_export import design_point_trajectory, export_case, heating_history
from hypyrider.atmosphere import R_AIR
from hypyrider.blunt_leading_edge import blunt_leading_edge
from hypyrider.conical_flow_analyzer import ConicalFlowAnalyzer
from hypyrider.heating import heating, surface_heating
from hypyrider.leading_edge import leading_edge_from_planform
from hypyrider.oblique_shock_solver import ObliqueShockSolver
from hypyrider.off_design_flow import OffDesignFlow, flat_upper_surface
from hypyrider.trajectory import trajectory_from_table
from hypyrider.waverider_geometry import build_lower_surface

INTERFACE = Path(__file__).parent.parent / "interface"
M_DESIGN, THETA_S = 8.0, np.radians(12)


@pytest.fixture(scope="module")
def surface():
    z = np.linspace(0, 2, 21)
    points = leading_edge_from_planform(-1 - 0.1 * z**2, z, THETA_S)
    return blunt_leading_edge(build_lower_surface(M_DESIGN, 1.4, THETA_S, points, 20), 0.005)


@pytest.fixture(scope="module")
def descent():
    """Slows from Mach 9 to 5 with incidence of either sign, starting and ending away from the design point."""
    return trajectory_from_table([0, 100, 200, 300], [38e3, 34e3, 30e3, 28e3], [2800, 2500, 2100, 1550], [0, 3, -1, 2])


# Flow over the upper surface

@pytest.mark.parametrize("M, alpha", [(3.0, 10.0), (8.0, 5.0), (10.0, 2.0)])
def test_expansion_against_direct_integration(M, alpha):
    """Integrates dV / V = d(angle) / sqrt(M^2 - 1) with the energy equation, without the Prandtl-Meyer function."""
    def rate(_, mach):
        return mach * (1 + 0.2 * mach**2) / np.sqrt(mach**2 - 1)
    expected = solve_ivp(rate, (0, np.radians(alpha)), [M], rtol=1e-10, atol=1e-10).y[0, -1]
    flow = flat_upper_surface(M, 1.4, alpha)
    assert np.isclose(flow["Mach"], expected, rtol=1e-7)
    assert np.isclose(flow["T_ratio"], (1 + 0.2 * M**2) / (1 + 0.2 * expected**2))
    assert np.isclose(flow["p_ratio"], flow["T_ratio"]**3.5)


def test_compression_and_zero_incidence_on_the_upper_surface():
    shock = ObliqueShockSolver(1.4).calculate_post_shock_conditions(8.0, np.radians(12))
    flow = flat_upper_surface(8.0, 1.4, -np.degrees(shock["delta"]))
    assert np.allclose([flow["p_ratio"], flow["T_ratio"], flow["Mach"]],
                       [shock["P2_P1"], shock["T2_T1"], shock["M2"]], rtol=1e-4)
    assert np.allclose(list(flat_upper_surface(8.0, 1.4, 0.0).values()), [1, 1, 8])


# Heating away from the design point

def test_off_design_heating_returns_the_design_point(surface):
    condition = FlightCondition.at_altitude(M_DESIGN, 30000)
    table = heating(surface, condition)
    same = heating(surface, condition, flow=OffDesignFlow(M_DESIGN, 1.4, THETA_S))
    for name in ("CH0_kg_m2_s", "h_r_J_kg", "p_w_Pa"):
        assert np.allclose(table[name], same[name], rtol=1e-3), name
    with pytest.raises(ValueError, match="off-design"):
        heating(surface, condition, alpha_deg=1.0)


@pytest.mark.parametrize("alpha, ratio, low, high", [
    (5, (0.178, 0.162, 0.157, 0.134, 0.126), 0.90, 1.02),
    (10, (0.249, 0.226, 0.204, 0.186, 0.170), 0.80, 0.90),
    (15, (0.299, 0.272, 0.241, 0.221, 0.197), 0.80, 0.90),
])
def test_cone_at_incidence(alpha, ratio, low, high):
    """
    NASA TN D-5450, Table I(b): windward side of a 15 deg cone at Mach 10.6.
    Crossflow thins the boundary layer there and is left out, so we are low.
    """
    M, T, half_angle = 10.6, 2000 / 1.8 / (1 + 0.2 * 10.6**2), np.radians(15)
    condition = FlightCondition(M, 1200 * 6894.76 / (1 + 0.2 * M**2)**3.5, T, T_wall=530 / 1.8,
                                transition_reynolds=np.inf)
    flow = OffDesignFlow(M, 1.4, ConicalFlowAnalyzer(M, 1.4).shock_angle(half_angle))
    edge = flow.edge_conditions([[np.cos(half_angle), -np.sin(half_angle), 0]], M, alpha)
    for x, measured in zip((0.207, 0.250, 0.293, 0.380, 0.466), ratio):
        s = np.linspace(0, x * 6 * 0.0254 / np.sin(half_angle), 300)
        CH0, h_r, _ = surface_heating(s, s, edge["p_ratio"] * condition.p, edge["T_ratio"] * T, edge["Mach"], condition)
        assert low < flux(CH0[-1], h_r[-1], condition.T_wall) / (measured * 19.0 * BTU_FT2_S) < high


# The exported folder

def test_design_point_case_passes_the_check(surface, tmp_path):
    folder = export_case(tmp_path / "case", surface, M_DESIGN, design_point_trajectory(M_DESIGN, 30000, 600))
    assert aerotherm.check(folder) == []
    stations = pd.read_csv(folder / "stations.csv")
    assert set(stations["region"]) == {"lower", "upper", "leading_edge"}
    assert "nose" in set(stations["station_id"])
    case = json.loads((folder / "case.json").read_text())
    for warning in ("UPPER LIMIT", "27% low", "ESTIMATED", "perfect gas"):
        assert warning.lower() in case["notes"].lower()


def test_trajectory_case_holds_what_heating_gives(surface, descent, tmp_path):
    folder = export_case(tmp_path, surface, M_DESIGN, descent, stations=None, T_wall=800.0, transition_reynolds=1e6)
    assert aerotherm.check(folder) == []
    history = pd.read_csv(folder / "heating.csv")
    flow = OffDesignFlow(M_DESIGN, 1.4, THETA_S)
    for step in descent.itertuples():
        condition = FlightCondition(step.V_m_s / np.sqrt(1.4 * R_AIR * step.T_inf_K), step.p_inf_Pa, step.T_inf_K,
                                    T_wall=800.0, transition_reynolds=1e6)
        table = heating(surface, condition, flow=flow, alpha_deg=step.alpha_deg)
        written = history[history["t_s"] == step.t_s]
        for name in ("CH0_kg_m2_s", "h_r_J_kg", "p_w_Pa"):
            assert np.allclose(written[name], table[name], rtol=1e-8), name
        assert list(written["bl_state"]) == list(table["bl_state"])
    assert set(history["bl_state"]) == {"laminar", "turbulent"}


def test_the_heat_shield_side_reads_the_same_flux(surface, descent, tmp_path):
    """The validator's conversion for today's heat-shield app gives back CH0 (h_r - h_w) at each written time."""
    rows = aerotherm.by_station(aerotherm.read(export_case(tmp_path, surface, M_DESIGN, descent))[1])["nose"]
    converted, lost = aerotherm.to_ablate(rows)
    assert lost == 0
    for row, (_, q, T_r) in zip(rows, converted[::20]):
        for T_wall in (300, 1500):
            assert np.isclose(q / (T_r - 300) * (T_r - T_wall),
                              row["CH0_kg_m2_s"] * (row["h_r_J_kg"] - 1200 * (T_wall - 298.15)))


def test_a_flight_too_slow_for_the_method_is_refused(surface):
    slow = trajectory_from_table([0, 10], [20e3, 20e3], [2400, 330])
    with pytest.raises(ValueError, match="t = 10 s"):
        heating_history(surface, M_DESIGN, slow)
    with pytest.raises(ValueError, match="two or more"):
        export_case("unused", surface, M_DESIGN, slow[:1])


def test_published_ablation_case():
    """Ablation Workshop series 2, case 2.1, rebuilt from Table 1 of the paper: the shared first test."""
    folder = INTERFACE / "examples" / "ablation_workshop_2_1"
    assert aerotherm.check(folder) == []
    converted, _ = aerotherm.to_ablate(aerotherm.by_station(aerotherm.read(folder)[1])["tc21"])
    hot = [q for t, q, _ in converted if 1 < t < 59]
    assert np.allclose(hot, 0.3 * (1.5e6 - 1200 * (300 - 298.15)))
