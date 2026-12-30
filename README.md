# HyPyRider

HyPyRider (**Hy**personic **Py**thon wave**Rider** design tool) builds waveriders from the flow behind a conical shock and computes the flow on them. It can then search for the shape with the best lift-to-drag ratio, or any other objective, within limits you set.

## What it does

| Capability | Module | Checked against |
| --- | --- | --- |
| Oblique shocks, isentropic relations | `oblique_shock_solver`, `isentropic_relations_solver` | Reference values |
| Flow between a conical shock and its cone (Taylor-Maccoll) | `taylor_maccoll_solver`, `conical_flow_analyzer` | An independent integration |
| Lower surface from a leading edge: grid, STL, Pointwise segments | `leading_edge`, `waverider_geometry` | The exact stream function |
| Pressure, lift and drag coefficients on a surface mesh | `lower_surface_pressure_solver` | Oblique shock at the leading edge |
| Lower-surface flow at other Mach numbers and incidence (estimate) | `off_design_flow` | NASA SP-3004 cone tables, oblique shock |
| Lift, drag with skin friction, volume and areas of the whole vehicle | `aerodynamics` | Momentum balance, flat-plate friction laws |
| Upper surface shaped by an expansion, as an option | `upper_surface` | Parabolic boattail of NACA TN 2972, Prandtl-Meyer flow, mass and momentum balance |
| Shape optimization within limits (Nelder-Mead) | `optimizer` | CFD of a published Mach 4 waverider, two NASA design codes at Mach 5 to 25, and a global search |
| 1976 standard atmosphere to 86 km | `atmosphere` | The standard's own tables |
| Trajectories, given or integrated | `trajectory` | Allen and Eggers, NACA TR-1381 |
| Axisymmetric method of characteristics | `moc_solver`, `moc_mesh`, `point` | Exact conical flow, then the checks of `upper_surface` |
| Mach cone through the nose and wingtip | `mach_cone_vertex` | Its definition |
| Velocity interpolation on a body-fitted grid | `metric_derivative_solver` | Its two methods agree |

Limit the size when you optimize. Lift-to-drag ratio alone barely depends on span, so without limits, shapes of very different span come out within 2% of each other (checked at Mach 8).

The upper surface is freestream-aligned unless you ask for an expansion surface with `optimize_waverider(..., expansion=True)` or `build_expansion_surface()`. For a 10 m vehicle at Mach 8 and 30 km (7 degree cone, turbulent, span at most 0.8 lengths), the optimizer finds:

| Limit | L/D, freestream-aligned | L/D, expansion |
| --- | --- | --- |
| Volume at least 20 m³ | 6.03 | 6.59 |
| Volumetric efficiency at least 0.15 | 5.95 | 6.51 |
| Volumetric efficiency at least 0.20 | 5.26 | no gain found |

These are inviscid design-point flows plus flat-plate friction, with the base at freestream pressure. No published result for a whole waverider with an expansion upper surface has been compared yet. An expansion surface makes the vehicle thin, so limit `thickness` or `volume` too.

Not there yet: blunt leading edges and heating.

Coordinates: x points downstream along the cone axis from the cone vertex, and the lower surface faces -y. Angles are in radians unless a name ends in `_deg`.

## Use

Needs Python 3.12 or newer.

```bash
git clone https://github.com/JuanPabloRoldan/HyPyRider.git
cd HyPyRider
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[plot]"
python examples/design_point.py   # one shape
python examples/optimize.py       # the best shape, about 10 seconds
python examples/optimize.py outputs expansion   # with an expansion upper surface, about 2 minutes
```

```python
import numpy as np
from hypyrider.leading_edge import leading_edge_from_planform
from hypyrider.waverider_geometry import build_lower_surface

theta_s = np.radians(20)
z = np.linspace(0, 2, 40)
leading_edge = leading_edge_from_planform(-1 - 0.1 * z**2, z, theta_s)
surface = build_lower_surface(M1=10, gamma=1.4, theta_s=theta_s, leading_edge=leading_edge)
surface.write_stl("lower_surface.stl", both_sides=True)
```

## Develop

```bash
pip install -r requirements-dev.txt   # the pinned versions CI uses
pytest
ruff check .
```

Both checks run in CI on every pull request. Every new solver needs a test against an exact or independent solution, and reference numbers must come from a document you have opened.

```text
src/hypyrider/   the package
examples/        scripts that use it
data/            input geometry
tests/           one test file per module
```

## License

No license has been chosen yet.
