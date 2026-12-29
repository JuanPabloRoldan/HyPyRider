import math

import pytest

from src.MachCone_Vertex_Finder import mach_vertex, read_nmb_file


@pytest.mark.parametrize("M", [8, 10, 12])
def test_nose_and_wingtip_lie_on_the_mach_cone(M):
    """Eqn 2.18 is defined by this property: the cone from the vertex with
    half-angle asin(1/M) passes through both the nose and the wingtip."""
    data = read_nmb_file("src/inputs/LeadingEdgeData_LeftSide.nmb")
    chords, L = data["non_dim_chords"], data["ref_length"]
    x_e, y_e, z_e = mach_vertex(chords, L, M)["mach_vertex_chords"] / L
    tan_mu = math.tan(math.asin(1 / M))

    for x, y, z in (chords[0], chords[-1]):
        radius = math.hypot(-y - y_e, z - z_e)  # the vertex has y positive downward
        assert math.isclose(radius, tan_mu * (x - x_e), rel_tol=1e-9)
