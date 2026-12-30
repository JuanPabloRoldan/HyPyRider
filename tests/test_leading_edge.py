import numpy as np

from hypyrider.leading_edge import leading_edge_from_planform, read_leading_edge


def test_read_leading_edge(tmp_path):
    """
    read_leading_edge() skips a fixed 6-line header, reads a point
    count, then parses exactly that many whitespace-delimited x/y/z rows
    (ignoring any extra columns or trailing rows beyond the stated count).
    """
    file_path = tmp_path / "leading_edge.nmb"
    lines = [
        "header line 1\n",
        "header line 2\n",
        "header line 3\n",
        "header line 4\n",
        "header line 5\n",
        "header line 6\n",
        "3\n",  # number of points
        "1.0 2.0 3.0 extra_col\n",
        "4.0 5.0 6.0\n",
        "7.0 8.0 9.0\n",
        "10.0 11.0 12.0\n",  # beyond the stated count; must be ignored
    ]
    file_path.write_text("".join(lines))

    points = read_leading_edge(str(file_path))

    assert np.array_equal(points, [[1, 2, 3], [4, 5, 6], [7, 8, 9]])


def test_planform_is_carried_onto_the_shock_cone():
    theta_s = np.radians(20)
    y, z = [-1.0, -1.2, -1.6], [0.0, 1.0, 3.0]
    leading_edge = leading_edge_from_planform(y, z, theta_s)
    assert np.array_equal(leading_edge[:, 1:], np.column_stack([y, z]))
    assert np.allclose(np.hypot(y, z), leading_edge[:, 0] * np.tan(theta_s))
