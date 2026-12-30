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
