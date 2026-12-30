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
| Lift, drag with skin friction, volume and areas of the whole vehicle, at any Mach number and incidence | `aerodynamics` | Momentum balance, flat-plate friction laws, NASA CFD and tunnel data at Mach 2.3 to 6 |
| Upper surface shaped by an expansion, as an option | `upper_surface` | Parabolic boattail of NACA TN 2972, Prandtl-Meyer flow, mass and momentum balance |
| Blunt leading edge of a given radius: shape, lift and drag | `blunt_leading_edge`, `aerodynamics` | Closed-form cylinder forces, cylinder tests at Mach 6.86 (NACA TN 3861), blunt waveriders from a NASA design code |
| Heating of the surfaces, the blunt edge and the nose: film coefficient and recovery enthalpy | `heating` | Cone tests at Mach 10.6, the Reentry F flight at Mach 20, swept-cylinder tests at Mach 4 and 8, exact boundary-layer solutions (NACA Report 1379), a NASA waverider design code |
| Heating along a trajectory, written as a folder for a heat-shield code | `aerotherm_export` | The interface validator, and a cone at up to 15 degrees incidence (NASA TN D-5450) |
| Shape optimization within limits (Nelder-Mead) | `optimizer` | CFD of a published Mach 4 waverider, two NASA design codes at Mach 5 to 25, and a global search |
| 1976 standard atmosphere to 86 km | `atmosphere` | The standard's own tables |
| Trajectories, given or integrated | `trajectory` | Allen and Eggers, NACA TR-1381 |
| Axisymmetric method of characteristics | `moc_solver`, `moc_mesh`, `point` | Exact conical flow, then the checks of `upper_surface` |
| Mach cone through the nose and wingtip | `mach_cone_vertex` | Its definition |
| Busemann inlet: wall and flow between two Mach numbers (inviscid, standalone) | `busemann_inlet` | NASA flowfield tables, published recoveries, conservation laws, a separate Euler solution |
| Busemann inlet with friction, a shortened front, starting limits and a separation warning (estimate) | `inlet_performance` | NACA wind-tunnel starting and separation data, four published shortened inlets, one published Mach 8 Navier-Stokes solution, exact laminar flat plate |
| Steady supersonic flow through an axisymmetric duct | `duct_march` | NASA CFD of a Mach 4 inlet, the Busemann solution |
| Velocity interpolation on a body-fitted grid | `metric_derivative_solver` | Its two methods agree |

Limit the size when you optimize. Lift-to-drag ratio alone barely depends on span, so without limits, shapes of very different span come out within 2% of each other (checked at Mach 8).

The upper surface is freestream-aligned unless you ask for an expansion surface with `optimize_waverider(..., expansion=True)` or `add_expansion_surface()`. For a 10 m vehicle at Mach 8 and 30 km (7 degree cone, turbulent, span at most 0.8 lengths), the optimizer finds:

| Limit | L/D, freestream-aligned | L/D, expansion |
| --- | --- | --- |
| Volume at least 20 m³ | 6.03 | 6.59 |
| Volumetric efficiency at least 0.15 | 5.95 | 6.51 |
| Volumetric efficiency at least 0.20 | 5.26 | no gain found |

These have the base at freestream pressure, the usual convention for comparing shapes. For a realistic base, pass `base_pressure_ratio=0.3` to `FlightCondition`. That is the estimate Cp = -1/M², within about 20% of X-15 flight data at Mach 4 and 5 (NASA TN D-6348) and Mach 6 tunnel data (NASA TN D-2761). `CD_base` reports the drag. L/D then falls to about 4.8 for the freestream-aligned shapes and 5.6 for the expansion shapes.

What limits the gain from an expansion surface:

- **Boundary layer.** The flow is inviscid with flat-plate friction on top. A thick boundary layer weakens the expansion: on short boattails with thick turbulent boundary layers at Mach 6, NASA TN D-2761 measured only about half of the inviscid suction (read from its Fig. 9). That is a severe case for a long vehicle, whose boundary layer is thinner relative to its length. With half the suction, the gains of 9% above fall to 3 to 5%. Resolving this needs viscous CFD.
- **Separation.** In the same report the flow left a two-dimensional surface descending at more than 12 degrees, at Mach 6. Separation is not modelled. `upper_angle` in the results is the steepest descent, and `limits={"upper_angle": (None, 12)}` keeps the optimizer below it. The shapes above reach 4 to 8 degrees.
- **No whole-vehicle test.** We found no published waverider with an expansion upper surface and force data. The two flow fields are checked separately.

An expansion surface makes the vehicle thin, so limit `thickness` or `volume` too.

A real leading edge needs a radius: pass `edge_radius` (metres) to `optimize_waverider`, or call `blunt_leading_edge` on a surface. Its drag is within 3.5% of measured cylinders. The edge is assumed not to disturb the rest of the lower surface, so keep the radius much smaller than the vehicle is thick.

`heating(surface, condition)` returns one row per cell with a film coefficient and a recovery enthalpy, so a heat-shield code can apply its own wall temperature: `q = CH0 (h_r - h_w)`. Against measurements:

| Where | Flow | Ours compared with measured |
| --- | --- | --- |
| Surfaces | Laminar | -6 to +13% (wind tunnel), 9 to 25% low (flight) |
| Surfaces | Turbulent | 0 to 13% low (flight, assumed 700 K wall) |
| Edge stagnation line | Laminar | -11 to +17% |
| Edge stagnation line | Turbulent | 0 to 18% high |
| Sides of the edge, to 60 degrees around | Laminar | -20 to +13% |
| Sides of the edge, to 60 degrees around | Turbulent | Up to 23% high |
| Windward side of a cone, 5 to 20 degrees incidence | Laminar | -7 to +9% |

One wind-tunnel set at low density is left out of the table: ours is 16 to 40% above it at zero incidence and 10 to 16% at incidence (its report, NASA TN D-5450, notes the drop and has no reason for it). The nose row is a sphere, an upper limit. The gas is perfect, and the drop in heating from edge bluntness and the extra heating near a transition front are left out. Transition on the surfaces is an input (`transition_reynolds`).

`export_case(folder, surface, M_design, trajectory)` writes that heating along a trajectory for a heat-shield code, with these limits in the `notes` of `case.json`. The format and its validator are in `interface/`. Check a folder with `python interface/aerotherm.py check FOLDER`. Heating of a waverider away from its design point is an estimate; only cones have been compared with measurements there.

An expansion upper surface keeps its design-point expansion angle at other Mach numbers and at incidence (`off_design_upper_conditions`). Against the method of characteristics on the same wall, designed for Mach 8 and flown at Mach 4 to 12, the suction is 3% low to 11% high. At incidence it is exact only for a planar expansion.

`analyze(surface, condition, flow, alpha_deg)` gives lift and drag away from the design point, with `flow = OffDesignFlow(M_design, gamma, theta_s)`. `trim` finds the angle of attack for a given lift, or for the best L/D. Against NASA CFD of a Mach 4 waverider from -4 to 8 degrees, lift is within 8% and drag within 3%. Far below the design Mach number lift is too high (10 to 18% at Mach 2.3 for a Mach 4 design), because pressure then leaks around the edge.

To optimize for a whole flight, give the optimizer its legs:

```python
legs = [Leg(FlightCondition.at_altitude(M, h), distance) for M, h, distance in
        ((5, 24000, 1), (8, 30000, 3), (10, 33000, 2))]
best = optimize_waverider(design, cone_angle, length, legs=legs, limits=limits)
```

Each leg is flown at its best angle of attack, at a given `lift` or at a fixed `alpha_deg`, and the average L/D over the distance is maximized. The design Mach number and cone angle stay as you set them, so try a few.

[docs/limits.md](docs/limits.md) lists what the method leaves out, how much that costs, and the paper that shows it.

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
python examples/export_heating.py # heating for a heat-shield code, about 30 seconds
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
result["separation"]               # "possible"
inlet_performance(inlet, FlightCondition.at_altitude(7, 28000), truncation_deg=4)  # front cut off
```

Some things need full CFD or a test, and are not attempted: how large a separated region gets, where the boundary layer turns turbulent, and inlets that are not round. The `inlet_performance` docstring gives a paper for the first two, with the size of the error.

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
interface/       file format shared with the heat-shield code, and its validator
tests/           one test file per module
```

## License

No license has been chosen yet.
