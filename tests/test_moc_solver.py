import numpy as np
import pytest
from scipy.integrate import solve_ivp

from hypyrider.moc_solver import AxisymMoC
from hypyrider.oblique_shock_solver import ObliqueShockSolver
from hypyrider.point import Point

# Wall/flow parameters matching examples/moc_mesh.py
# (M_inf=7, gamma=1.2, at 30,000 m). q_max computed the same way build_moc_mesh()
# computes it, so these fixture points are self-consistent with a real mesh.
GAMMA = 1.2
Q_MAX = 2169.5234831639873
WALL_PARAMS = {"x1": 3.5010548, "x2": 9.39262, "r1": 3.5507, "r2": 2.5}


@pytest.fixture
def solver():
    return AxisymMoC(q_max=Q_MAX, gamma=GAMMA, wall_params=WALL_PARAMS)


def test_solve_internal_point_matches_known_mesh_point(solver):
    """
    Regression test: PA/PB/expected-PC below were captured from an actual
    run of the mesh builder with the parameters above (points
    mesh[9][5], mesh[10][4], mesh[10][5]). This locks in current behavior
    as a change-detector for solve_internal_point -- it is NOT an
    independent verification. The conical-flow test below is one, and
    test_upper_surface.py compares whole flows with published results.
    """
    PA = Point(x=5.148697413726159, r=3.54749733765658, theta=-0.06749373622574202,
               M=7.41593070819111, q=1995.660259749471)
    PB = Point(x=5.111178875710549, r=3.5896159582877574, theta=-0.05229025710246242,
               M=7.3195636557447825, q=1991.603615559419)

    PC = solver.solve_internal_point(PA, PB)

    assert np.isclose(PC.x, 5.278803348157691, rtol=1e-6)
    assert np.isclose(PC.r, 3.556342326626543, rtol=1e-6)
    assert np.isclose(PC.theta, -0.06734593291497436, rtol=1e-5, atol=1e-8)
    assert np.isclose(PC.M, 7.414713702532491, rtol=1e-6)
    assert np.isclose(PC.q, 1995.6098612984088, rtol=1e-6)


def test_solve_wall_point_succeeds_when_intersection_exists(solver):
    """
    Regression test using a real point from a successful mesh row (see
    test_solve_internal_point_matches_known_mesh_point for provenance
    notes). Note this PB's x (10.08) is already past wall_params["x2"]
    (9.39) -- the predictor line still happens to intersect the
    extrapolated parabola here, it just isn't guaranteed to in general
    (see the next test).
    """
    PB = Point(x=10.083353806578721, r=2.3018799591411687, theta=-0.3524007055176659,
               M=9.437497666282209, q=2057.1127917634576)

    PC = solver.solve_wall_point(PB)

    assert PC is not None
    assert np.isfinite(PC.x) and np.isfinite(PC.r)


def test_solve_wall_point_returns_none_past_wall_domain(solver):
    """
    The mesh in examples/moc_mesh.py first misses the wall at row 18, where
    PB.x = 11.27 is about 20% beyond wall_params["x2"] = 9.39. The mesh has
    outrun the geometry it was given; the line/parabola quadratic is right.
    """
    PB = Point(x=11.274089564764987, r=1.806896382021175, theta=-0.4059541829010448,
               M=9.778682440734498, q=2064.2686118427255)

    with pytest.warns(UserWarning, match="does not meet the wall"):
        assert solver.solve_wall_point(PB) is None


@pytest.mark.parametrize("M", [4, 10])
def test_interior_point_converges_to_exact_conical_flow(M):
    """
    The flow between a cone and its shock is an exact axisymmetric solution, so
    it tests the terms that make the equations axisymmetric. Two points of a
    Taylor-Maccoll solution, integrated here with scipy, must give a third. The
    error of one second-order step falls as the cube of its size.
    """
    gamma, shock_angle = 1.4, np.radians(20)
    shock = ObliqueShockSolver(gamma).calculate_post_shock_conditions(M, shock_angle)
    V = (1 + 2 / ((gamma - 1) * shock["M2"]**2))**-0.5  # over the limiting speed

    def taylor_maccoll(angle, velocity):
        v_r, v_t = velocity
        a2 = (gamma - 1) / 2 * (1 - v_r**2 - v_t**2)
        return [v_t, (v_t**2 * v_r - a2 * (2 * v_r + v_t / np.tan(angle))) / (a2 - v_t**2)]

    beta = shock_angle - shock["delta"]
    flow = solve_ivp(taylor_maccoll, (shock_angle, np.radians(18.5)), [V * np.cos(beta), -V * np.sin(beta)],
                     rtol=1e-12, atol=1e-13, dense_output=True).sol

    def exact(x, r):
        angle = np.arctan2(r, x)
        v_r, v_t = flow(angle)
        q = np.hypot(v_r, v_t)
        return Point(x, r, angle + np.arctan2(v_t, v_r), np.sqrt(2 / ((gamma - 1) * (q**-2 - 1))), q)

    solver, middle, errors = AxisymMoC(1.0, gamma, {}), np.tan(np.radians(19)), []
    for size in (0.02, 0.01):
        C = solver.solve_internal_point(exact(1, middle - 0.2 * size), exact(1, middle + 0.2 * size), 50, 1e-14)
        errors.append(np.abs([C.theta - exact(C.x, C.r).theta, C.q - exact(C.x, C.r).q]))
    assert np.all(errors[1] < 1e-7)
    assert np.allclose(errors[0] / errors[1], 8, rtol=0.1)
