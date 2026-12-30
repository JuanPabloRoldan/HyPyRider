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
| Shape optimization within limits (Nelder-Mead) | `optimizer` | CFD of a published Mach 4 waverider, two NASA design codes at Mach 5 to 25, and a global search |
| 1976 standard atmosphere to 86 km | `atmosphere` | The standard's own tables |
| Trajectories, given or integrated | `trajectory` | Allen and Eggers, NACA TR-1381 |
| Axisymmetric method of characteristics | `moc_solver`, `moc_mesh`, `point` | Regression values only |
| Mach cone through the nose and wingtip | `mach_cone_vertex` | Its definition |
| Busemann inlet: wall and flow between two Mach numbers (inviscid, standalone) | `busemann_inlet` | NASA flowfield tables, published recoveries, conservation laws, a separate Euler solution |
| Inlet starting limits, and friction losses in a Busemann inlet (turbulent, estimate) | `inlet_performance` | NACA wind-tunnel starting data, one published Mach 8 Navier-Stokes solution |
| Steady supersonic flow through an axisymmetric duct | `duct_march` | NASA CFD of a Mach 4 inlet, the Busemann solution |
| Velocity interpolation on a body-fitted grid | `metric_derivative_solver` | Its two methods agree |

Limit the size when you optimize. Lift-to-drag ratio alone barely depends on span, so without limits, shapes of very different span come out within 2% of each other (checked at Mach 8).

Not there yet: blunt leading edges, heating, and expansion upper surfaces. The upper surface is freestream-aligned.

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

A Busemann inlet is designed on its own, not joined to a waverider:

```python
from hypyrider.busemann_inlet import design_busemann_inlet

inlet = design_busemann_inlet(M1=7, M_exit=3)
inlet.contour                  # wall x and r, exit radius 1
inlet.total_pressure_recovery  # 0.949
inlet.contraction_ratio        # 23.3
```

Lengths are in metres once friction is involved:

```python
from hypyrider.aerodynamics import FlightCondition
from hypyrider.inlet_performance import inlet_performance

inlet = design_busemann_inlet(M1=7, M_exit=3, exit_radius=0.1)
result = inlet_performance(inlet, FlightCondition.at_altitude(7, 28000))
result["total_pressure_recovery"]  # 0.60; friction=False gives 0.949
result["starting"]                 # "needs starting aid"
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
