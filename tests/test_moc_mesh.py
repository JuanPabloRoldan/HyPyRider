import numpy as np

from hypyrider.moc_mesh import build_moc_mesh

WALL = {"x1": 3.5010548, "x2": 9.39262, "r1": 3.5507, "r2": 2.5}
A_INF = np.sqrt(1.2 * 287 * 231.64)


def test_mesh_reproduces_the_points_used_in_test_moc_solver():
    mesh = build_moc_mesh(7, A_INF, 1.2, WALL, n_rows=11)
    assert [len(row) for row in mesh] == list(range(1, 12))
    assert np.isclose(mesh[9][5].x, 5.148697413726159, rtol=1e-6)
    assert np.isclose(mesh[10][5].M, 7.414713702532491, rtol=1e-6)


def test_wall_points_follow_the_wall():
    mesh = build_moc_mesh(7, A_INF, 1.2, WALL, n_rows=11)
    k = (WALL["r2"] - WALL["r1"]) / (WALL["x2"] - WALL["x1"])**2
    for row in mesh[1:]:
        wall = row[-1]
        assert np.isclose(wall.r, WALL["r1"] + k * (wall.x - WALL["x1"])**2)
        assert np.isclose(np.tan(wall.theta), 2 * k * (wall.x - WALL["x1"]))
