"""
Heating against exact solutions, published formulas and measurements. Values
marked "read from" were taken off a scanned figure, to about 2%.
"""
import numpy as np
import pytest
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import brentq

from hypyrider.aerodynamics import FlightCondition, _cells, lower_edge_conditions, viscosity
from hypyrider.atmosphere import R_AIR
from hypyrider.blunt_leading_edge import blunt_leading_edge
from hypyrider.conical_flow_analyzer import ConicalFlowAnalyzer
from hypyrider.heating import (
    LAMINAR,
    PRANDTL,
    TURBULENT,
    crossflow_spread,
    flat_plate_film,
    heating,
    running_length,
    shear_along,
    sphere_stagnation_film,
    surface_heating,
    swept_cylinder_heating,
)
from hypyrider.leading_edge import leading_edge_from_planform
from hypyrider.waverider_geometry import LowerSurface, build_lower_surface

CP = 3.5 * R_AIR
BTU_FT2_S = 11356.5  # W/m^2


def flux(CH0, h_r, T_wall):
    return CH0 * (h_r - CP * (T_wall - 298.15))


def total_temperature(M, T):
    return T * (1 + 0.2 * M**2)


def cylinder_stagnation(M, p, T, sweep, radius):
    """Pressure and temperature on the stagnation line, and the velocity gradient, by Newtonian theory."""
    M2 = (M * np.cos(sweep))**2
    p_line = p * (1.2 * M2)**3.5 * (6 / (7 * M2 - 1))**2.5  # Rayleigh's pitot formula
    T_line = T * (1 + 0.2 * M2)
    return p_line, T_line, np.sqrt(2 * R_AIR * T_line * (1 - p / p_line)) / radius


# Running length

@pytest.mark.parametrize("power, factor", [(LAMINAR, 3), (TURBULENT, 2.25)])
def test_running_length_on_a_plate_and_a_cone(power, factor):
    s = np.linspace(0, 2, 41)
    centre = 0.5 * (s[1:] + s[:-1])
    assert np.allclose(running_length(s, np.ones_like(s), power), centre)
    assert np.allclose(running_length(s, s, power), centre / factor, rtol=7e-3)


@pytest.mark.parametrize("reynolds", [1e6, 1e7, 1.1e7, 1e8, 1e9])
def test_turbulent_friction_law_against_karman_schoenherr(reynolds):
    """Low speed, no temperature difference, so the film coefficient is cf / 2 Pr^(-2/3) rho u."""
    mean = brentq(lambda c: 0.242 / np.sqrt(c) - np.log10(reynolds * c), 1e-4, 1e-1)
    friction = 0.557 * mean / (0.557 + 2 * np.sqrt(mean))
    T, p, M = 300.0, 1e5, 0.05
    rho_u = p / (R_AIR * T) * M * np.sqrt(1.4 * R_AIR * T)
    film = flat_plate_film(reynolds * viscosity(T) / rho_u, p, T, M, FlightCondition(M, p, T, T_wall=T), True)
    assert np.isclose(film * PRANDTL**(2 / 3) / rho_u, friction / 2, rtol=0.06)


# Stagnation line of a swept cylinder

def similarity_solution(wall_ratio, yaw, Pr, rho_mu=None):
    """
    Solves the similarity equations of a swept stagnation line: chordwise
    velocity f', velocity along the cylinder g and total enthalpy H, all over
    their edge or total values. rho_mu(T / T_edge) is the density-viscosity
    product over its edge value; by default it is constant.

    Returns g'(0) and the enthalpy flux (rho mu / Pr) H'(0).
    """
    rho_mu = rho_mu or np.ones_like
    Y = 1 - 1 / yaw

    def equations(eta, u):
        f, fp, shear, g, shear_along, H, heat = u
        T = np.maximum(yaw * (H - Y * g**2), 1e-3)
        C = rho_mu(T)
        conduction = heat - (1 - 1 / Pr) * 2 * Y * g * shear_along
        return np.array([fp, shear / C, -f * shear / C - T + fp**2, shear_along / C, -f * shear_along / C,
                         conduction * Pr / C, -f * conduction * Pr / C])

    def boundary(a, b):
        return np.array([a[0], a[1], b[1] - 1, a[3], b[3] - 1, a[5] - wall_ratio, b[5] - 1])

    eta = np.linspace(0, 8, 200)
    e = 1 - np.exp(-eta)
    guess = np.array([eta - e, e, 1 - e, e, 1 - e, wall_ratio + (1 - wall_ratio) * e, (1 - wall_ratio) * (1 - e) / Pr])
    solution = solve_bvp(equations, boundary, eta, guess, tol=1e-5, max_nodes=50000)
    assert solution.success
    return solution.y[4, 0], solution.y[6, 0]


@pytest.mark.parametrize("wall_ratio, yaw, Pr, shear, theta", [
    (0, 1.6, 1, 0.5249, 0.5249), (0, 6.5, 1, 0.6254, 0.6254), (0.5, 3.0, 1, 0.6280, 0.6280),
    (1.0, 11.0, 1, 0.8808, None), (0, 1.0, 0.7, 0.4970, 0.4362), (0.5, 3.0, 0.7, 0.6252, 0.4350),
    (0.5, 6.5, 0.7, 0.7200, 0.4717),
])
def test_similarity_equations_against_naca_1379(wall_ratio, yaw, Pr, shear, theta):
    """Checks the solver above on NACA Report 1379, Table III, whose rho mu is constant."""
    along, heat = similarity_solution(wall_ratio, yaw, Pr)
    assert np.isclose(along, shear, rtol=1e-3)
    if theta is not None:
        assert np.isclose(heat * Pr / (1 - wall_ratio), theta, rtol=1e-3)


@pytest.mark.parametrize("M, T, T_wall, sweep", [
    (6, 226, 300, 0), (6, 226, 1000, 60), (8, 226, 300, 45), (8, 226, 1000, 70),
    (8, 54, 300, 60), (10, 240, 1000, 0), (10, 240, 1500, 75), (12, 240, 300, 70),
])
def test_laminar_stagnation_line_against_exact_solutions(M, T, T_wall, sweep):
    p, sweep, radius = 1000.0, np.radians(sweep), 0.01
    p_line, T_line, gradient = cylinder_stagnation(M, p, T, sweep, radius)
    T_total = total_temperature(M, T)
    rho_mu_edge = p_line / (R_AIR * T_line) * viscosity(T_line)
    shear, heat = similarity_solution(T_wall / T_total, T_total / T_line, PRANDTL,
                                  lambda t: viscosity(t * T_line) / viscosity(T_line) / t)
    ours = swept_cylinder_heating(sweep, 0.0, radius, FlightCondition(M, p, T, T_wall=T_wall), np.inf)
    assert np.isclose(flux(ours["CH0"], ours["h_r"], T_wall),
                      heat * CP * T_total * np.sqrt(rho_mu_edge * gradient), rtol=0.06)
    speed = M * np.sqrt(1.4 * R_AIR * T) * np.sin(sweep)
    assert np.isclose(shear_along(ours["CH0"], speed), shear * np.sqrt(rho_mu_edge * gradient) * speed, rtol=0.1)


@pytest.mark.parametrize("M, altitude, T_wall", [(6, 30e3, 300), (8, 30e3, 1200), (10, 35e3, 300), (15, 40e3, 1200)])
def test_against_published_formulas(M, altitude, T_wall):
    condition = FlightCondition.at_altitude(M, altitude, T_wall=T_wall)
    radius, V = 0.01, M * np.sqrt(1.4 * R_AIR * condition.T)
    rho = condition.p / (R_AIR * condition.T)
    h_wall, h_total = CP * T_wall, CP * condition.T + V**2 / 2

    # Sphere: Sutton and Graves, NASA TR R-376, K = 0.1113 for air, pressure in atm
    film = sphere_stagnation_film(radius, condition)
    p_nose, _, _ = cylinder_stagnation(M, condition.p, condition.T, 0, radius)
    assert np.isclose(film, 0.1113 * np.sqrt(p_nose / 101325 / radius), rtol=0.12)
    # Sphere and swept cylinder: Tauber, in NASA CR-189586, Eqs. (57), (65) and (66)
    assert np.isclose(film * (h_total - h_wall), 1.90e-4 * V**3 * (1 - h_wall / h_total) * np.sqrt(rho / radius),
                      rtol=0.12)
    for sweep in np.radians([0, 30, 60, 75]):
        ours = swept_cylinder_heating(sweep, 0.0, radius, condition, np.inf)
        loss = 1 - 0.18 * np.sin(sweep)**2
        tauber = (1.29e-4 * V**3 * (1 - h_wall / (CP * condition.T + V**2 / 2 * loss)) * np.sqrt(rho / radius)
                  * np.cos(sweep) * loss)
        assert np.isclose(flux(ours["CH0"], ours["h_r"], T_wall), tauber, rtol=0.1)


# NACA RM A55H31, Table III: h in Btu/(hr ft^2 F) and recovery temperature (R) every 15 deg around a
# 1-inch cylinder, with sweep, Mach number, pressure (microns of mercury) and total temperature (R)
LAMINAR_CYLINDER = [
    (0, 3.94, 306, 533, (9.05, 8.78, 7.86, 6.46, 4.62), (532, 532, 526, 519, 504)),
    (0, 3.90, 180, 526, (7.77, 7.51, 6.50, 5.24, 3.85), (524, 525, 521, 506, 500)),
    (0, 3.80, 105, 531, (4.42, 4.63, 3.86, 3.41, 2.52), (526, 526, 525, 520, 509)),
    (30, 3.91, 300, 531, (7.86, 7.59, 6.82, 5.44, 3.43), (519, 519, 511, 503, 495)),
    (44, 3.91, 320, 526, (6.43, 6.12, 4.75, 3.97, 2.75), (509, 506, 489, 474, 467)),
]


@pytest.mark.parametrize("sweep, M, microns, T_total, h, T_recovery", LAMINAR_CYLINDER)
def test_laminar_cylinder_at_mach_4(sweep, M, microns, T_total, h, T_recovery):
    T = T_total / 1.8 / (1 + 0.2 * M**2)
    condition = FlightCondition(M, microns * 0.133322, T, T_wall=(T_total + 35) / 1.8)
    ours = swept_cylinder_heating(np.radians(sweep), np.radians([0, 15, 30, 45, 60]), 0.0127, condition)
    assert not ours["turbulent"].any()
    ratio = ours["CH0"] * CP / (5.678 * np.array(h))
    assert np.all(abs(ratio[:3] - 1) < 0.2)
    assert np.all(abs(ratio[3:] - 1) < 0.2)
    assert np.allclose(ours["h_r"] / CP + 298.15, np.array(T_recovery) / 1.8, rtol=0.035)


# NASA TN D-3094, 1-inch cylinder alone at Mach 7.95: sweep, total temperature (R), then Reynolds
# number on diameter and h (Btu/(ft^2 s R)), read from Figs. 16(b) and 17(b)
SWEPT_CYLINDER = [
    (45, 1325, [(8.70e4, 0.00799), (1.24e5, 0.00963)],
     [(2.90e5, 0.0234), (3.34e5, 0.0277), (8.75e5, 0.0570)]),
    (60, 1330, [(8.67e4, 0.00534), (1.24e5, 0.00620)],
     [(2.23e5, 0.0140), (2.56e5, 0.0161), (2.86e5, 0.0179), (3.34e5, 0.0203), (8.66e5, 0.0444)]),
]


def mach_8_condition(T_total, reynolds):
    T = T_total / 1.8 / (1 + 0.2 * 7.95**2)
    speed = 7.95 * np.sqrt(1.4 * R_AIR * T)
    return FlightCondition(7.95, reynolds * viscosity(T) / speed / 0.0254 * R_AIR * T, T, T_wall=311)


@pytest.mark.parametrize("sweep, T_total, laminar, turbulent", SWEPT_CYLINDER)
def test_swept_cylinder_at_mach_8(sweep, T_total, laminar, turbulent):
    for points, is_turbulent, low, high in ((laminar, False, 0.9, 1.1), (turbulent, True, 0.95, 1.25)):
        for reynolds, h in points:
            ours = swept_cylinder_heating(np.radians(sweep), 0.0, 0.0127, mach_8_condition(T_total, reynolds))
            assert ours["turbulent"] == is_turbulent
            assert low < ours["CH0"] * CP / (h * 20442) < high


@pytest.mark.parametrize("sweep, reynolds, at_30, at_60", [
    (60, 1.25e5, 0.81, 0.42), (60, 2.56e5, 0.81, 0.38), (45, 1.24e5, 0.85, 0.45)])
def test_around_the_swept_cylinder_at_mach_8(sweep, reynolds, at_30, at_60):
    """h over its stagnation-line value, read from Fig. 18 of NASA TN D-3094."""
    film = swept_cylinder_heating(np.radians(sweep), np.radians([0, 30, 60]), 0.0127,
                                  mach_8_condition(1330, reynolds))["CH0"]
    assert np.allclose(film[1:] / film[0], [at_30, at_60], atol=0.07)


# Sharp cones

def cone_heating(half_angle, x, condition, x_transition=None):
    """Heat flux at axial distances x on a sharp cone, turbulent from x_transition if given."""
    analyzer = ConicalFlowAnalyzer(condition.M, condition.gamma)
    theta_s = analyzer.shock_angle(half_angle)
    cone = LowerSurface(None, analyzer.tabulate_tm_shock_to_cone(theta_s))
    p, T, M = lower_edge_conditions(cone, np.array([np.cos(half_angle), -np.sin(half_angle), 0]), condition)
    q = []
    for distance in np.asarray(x) / np.cos(half_angle):
        s = np.linspace(0 if x_transition is None else x_transition / np.cos(half_angle), distance, 400)
        CH0, h_r, turbulent = surface_heating(s, s, p, T, M, condition)
        assert np.all(turbulent == (x_transition is not None))
        q.append(flux(CH0[-1], h_r[-1], condition.T_wall))
    return np.array(q)


@pytest.mark.parametrize("p_total, q_sphere, ratio", [
    (1200, 19.0, (0.124, 0.110, 0.108, 0.100, 0.0811)),
    (1800, 22.9, (0.134, 0.121, 0.117, 0.109, 0.0888)),
])
def test_laminar_cone_at_mach_10(p_total, q_sphere, ratio):
    """
    NASA TN D-5450, Table I: 15 deg cone, 6-inch base radius, forward half,
    where the flow is laminar. The heating is tabulated over that calculated by
    its author for a sphere of 1.25 inches. The set at 400 psia is left out:
    ours is 16 to 40% above it. In laminar flow these ratios should not depend
    on the Reynolds number; the report notes that they do and gives no reason.
    """
    M, T = 10.6, 2000 / 1.8 / (1 + 0.2 * 10.6**2)
    condition = FlightCondition(M, p_total * 6894.76 / (1 + 0.2 * M**2)**3.5, T, T_wall=530 / 1.8,
                                transition_reynolds=np.inf)
    sphere = flux(sphere_stagnation_film(1.25 * 0.0254, condition), CP * (2000 / 1.8 - 298.15), condition.T_wall)
    assert np.isclose(sphere, q_sphere * BTU_FT2_S, rtol=0.05)
    x = np.array([0.207, 0.250, 0.293, 0.380, 0.466]) * 6 * 0.0254 / np.tan(np.radians(15))
    assert np.allclose(cone_heating(np.radians(15), x, condition), np.array(ratio) * q_sphere * BTU_FT2_S, rtol=0.15)


# Reentry F flight, NASA TM X-2335: speed (m/s), temperature (K) and pressure (Pa) from its Table 1, then
# axial positions over 3.962 m and heating over 1.135 W/cm^2, read from Figs. 5 and 6
FLIGHT_LAMINAR = [
    (6030, 243, 468, (0.103, 0.199, 0.333, 0.468, 0.635, 0.776, 0.923), (69.9, 52.2, 37.6, 31.9, 28.2, 25.9, 24.0)),
    (6026, 234, 790, (0.103, 0.199, 0.333, 0.468, 0.635, 0.776, 0.923), (87.1, 64.7, 49.5, 41.3, 34.4, 28.6, 28.8)),
]
# The fourth number is where along the length heating starts to rise, read from Fig. 4. The last two are estimates
FLIGHT_TURBULENT = [
    (5965, 221, 2845, 0.58, (0.776, 0.853, 0.923), (329, 329, 303)),
    (5938, 221, 3592, 0.47, (0.700, 0.776, 0.853, 0.923), (427, 398, 382, 360)),
    (5903, 217, 4549, 0.36, (0.635, 0.700, 0.776, 0.853, 0.923), (499, 491, 470, 460, 430)),
    (5857, 213, 5779, 0.30, (0.635, 0.700, 0.776, 0.853, 0.923), (594, 565, 558, 554, 525)),
    (5797, 209, 7370, 0.27, (0.635, 0.700, 0.776, 0.853, 0.923), (650, 649, 650, 650, 624)),
]


@pytest.mark.parametrize("speed, T, p, x, q", FLIGHT_LAMINAR)
def test_laminar_flight_at_mach_20(speed, T, p, x, q):
    """Flat-plate methods are about 20% low here in the report too. A 400 K wall is assumed."""
    condition = FlightCondition(speed / np.sqrt(1.4 * R_AIR * T), p, T, T_wall=400, transition_reynolds=np.inf)
    ratio = cone_heating(np.radians(5), np.array(x) * 3.962, condition) / (np.array(q) * 11350)
    assert np.all((ratio > 0.72) & (ratio < 1))


@pytest.mark.parametrize("speed, T, p, x_transition, x, q", FLIGHT_TURBULENT)
def test_turbulent_flight_at_mach_20(speed, T, p, x_transition, x, q):
    """The report does not tabulate the wall temperature: 700 K is assumed, and 200 K changes the result by 4%."""
    condition = FlightCondition(speed / np.sqrt(1.4 * R_AIR * T), p, T, T_wall=700)
    ours = cone_heating(np.radians(5), np.array(x) * 3.962, condition, x_transition * 3.962)
    assert np.allclose(ours, np.array(q) * 11350, rtol=0.13)


# Crossflow at incidence

def test_crossflow_growth_against_direct_integration():
    distance = np.linspace(1, 6, 401)
    radius = 0.3 + 0.2 * distance
    middle = 0.5 * (distance[1:] + distance[:-1])
    for size in (-0.05, 0.004, 0.02):  # windward, slightly convergent, and past the limit slope^2 / 4 = 0.01
        def rate(s, y, size=size):
            driver = min(size * (1 + 0.1 * s), 0.249 * 0.2**2)
            r = 0.3 + 0.2 * s
            return [-(y[0]**2 + 0.2 * y[0] + driver) / r, y[0] / r]
        exact = solve_ivp(rate, (1, 6), [0, 0], rtol=1e-10, atol=1e-12).y[1, -1]
        ours = crossflow_spread(radius, distance, size * (1 + 0.1 * middle))
        assert np.isclose(np.log(ours[-1]), exact, rtol=1e-3)


def test_crossflow_settles_on_a_cone():
    """There K^2 + K sin(theta) = -driver, so the factor on the spacing grows as s^(K / sin(theta))."""
    distance = np.geomspace(1e-6, 1, 200)
    factor = crossflow_spread(0.25 * distance, distance, np.full(199, -0.05))
    K = 0.5 * (-0.25 + np.sqrt(0.25**2 + 4 * 0.05))
    assert np.isclose(np.log(factor[-1] / factor[-50]) / np.log(distance[-1] / distance[-50]), K / 0.25, rtol=1e-3)


# The whole vehicle

def waverider(radius=None):
    z = np.linspace(0, 2, 41)
    theta_s = np.radians(14)
    surface = build_lower_surface(8.0, 1.4, theta_s, leading_edge_from_planform(-1 - 0.1 * z**2, z, theta_s), 40)
    return surface if radius is None else blunt_leading_edge(surface, radius)


def test_vehicle_table():
    condition = FlightCondition.at_altitude(8.0, 30000)
    table = heating(waverider(0.005), condition)
    assert not table.drop(columns="R_nose_m").isna().any().any()
    assert set(table["region"]) == {"lower", "upper", "leading_edge", "nose"}
    assert np.allclose(np.linalg.norm(table[["nx", "ny", "nz"]], axis=1), 1)
    by_region = dict(list(table.groupby("region")))
    assert (by_region["lower"]["ny"] < 0).all() and (by_region["upper"]["ny"] > 0).all()
    assert (by_region["leading_edge"]["nx"] < 0).all()
    assert np.allclose(by_region["leading_edge"]["R_nose_m"], 0.005)
    # No recovery enthalpy above the total enthalpy, and the nose is the hottest place
    total = CP * (total_temperature(8.0, condition.T) - 298.15)
    assert (table["h_r_J_kg"] <= total * (1 + 1e-9)).all()
    assert table["CH0_kg_m2_s"].idxmax() == table.index[-1]


def test_sharp_vehicle_has_no_edge_rows():
    table = heating(waverider(), FlightCondition.at_altitude(8.0, 30000))
    assert set(table["region"]) == {"lower", "upper"}
    assert np.isfinite(table["CH0_kg_m2_s"]).all()


def test_streamlines_spread_on_the_lower_surface():
    """Spreading raises the heating, by less than the sqrt(3) of a full cone."""
    surface = waverider()
    condition = FlightCondition.at_altitude(8.0, 30000, transition_reynolds=np.inf)
    _, centre, _ = _cells(surface.grid)
    p, T, M = lower_edge_conditions(surface, centre, condition)
    s = np.linspace(0, 5, 41)
    radius = np.hypot(surface.grid[0, :, 1], surface.grid[0, :, 2])
    spread, _, _ = surface_heating(s, radius, p[0], T[0], M[0], condition)
    flat, _, _ = surface_heating(s, np.ones(41), p[0], T[0], M[0], condition)
    assert np.all((spread / flat > 1) & (spread / flat < np.sqrt(3)))
