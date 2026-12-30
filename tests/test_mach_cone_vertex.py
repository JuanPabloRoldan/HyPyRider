import numpy as np
import pytest

from hypyrider.leading_edge import read_leading_edge
from hypyrider.mach_cone_vertex import mach_cone_vertex


@pytest.mark.parametrize("M", [8, 10, 12])
def test_nose_and_wingtip_lie_on_the_mach_cone(M):
    """Eqn 2.18 is defined by this property: the cone from the vertex with
    half-angle asin(1/M) passes through both the nose and the wingtip."""
    leading_edge = read_leading_edge("data/leading_edge_m10_20deg.nmb")
    vertex = mach_cone_vertex(leading_edge, M)
    for x, y, z in leading_edge[[0, -1]] - vertex:
        assert np.isclose(np.hypot(y, z), np.tan(np.arcsin(1 / M)) * x, rtol=1e-9)


def test_wingtip_below_the_cone_axis():
    leading_edge = np.array([[4.0, -0.8, 0.0], [14.0, -2.1, 1.75]])
    vertex = mach_cone_vertex(leading_edge, 8)
    assert vertex[1] > leading_edge[1, 1]
    for x, y, z in leading_edge - vertex:
        assert np.isclose(np.hypot(y, z), np.tan(np.arcsin(1 / 8)) * x, rtol=1e-9)
