[Manual](README.md)

# Shape

A waverider is cut out of a flow that is already known. HyPyRider solves the flow around a cone, takes a leading edge on its shock, and follows the streamlines from there to the base.

<img src="../images/how_it_works.png" alt="Solve the flow around a cone, trace streamlines from a leading edge, keep the shape" width="100%">

## Build one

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

Any curve on the shock cone works as a leading edge. `write_stl` saves the surface for CAD, meshing or printing.

<img src="../images/shapes.png" alt="A narrow, a medium and a wide waverider with their lift-to-drag ratios" width="100%">

These three come from the same cone at Mach 8. Only the leading edge differs. Each is the [best shape](optimize.md) at its span, 10 m long.

## Draw the shock yourself

A single cone always gives a round shock, and the flow under the vehicle fans out sideways. With osculating cones you draw the shock at the base instead, and every strip of the vehicle gets the cone that fits the curve there. Where the shock is flat, the flow is even, which suits an inlet under the body.

<img src="../images/osculating.png" alt="A vehicle from one cone with a round shock, and one from many cones with a flat shock, with the pressure behind each" width="100%">

The lower pictures are computed by a separate 3D solver without friction (`marching_euler`), which knows nothing of cones. It starts 1 m behind the nose, so its shock is a little higher in the middle than the drawn one.

```python
from hypyrider.osculating_cones import ShockCurve, build_osculating_surface

theta_s = np.radians(10.3)
depth = 10 * np.tan(theta_s)                        # of the shock below the nose, for a length of 10 m
shock = ShockCurve(depth, half_span=3.8, rise=0.4 * depth, flat=1.9)   # flat out to 1.9 m
z = np.linspace(0, 3.8, 60)
y = -0.6 * depth * (z / 3.8)**1.5                   # leading edge from the front: starts at the nose, ends on the shock
surface = build_osculating_surface(M1=8, gamma=1.4, theta_s=theta_s, y=y, z=z, shock=shock)
```

Everything else works on this surface as on any other. For the flow away from the design point, use `OffDesignFlow(8, 1.4, theta_s)`. The optimizer can search these shapes too, with the flat part as a limit:

```python
best = optimize_waverider(design, cone_angle, length, osculating=True, edge_radius=0.01,
                          limits={"volume": (20, None), "span_to_length": (None, 0.8), "flat": (0.4, None)})
```

A flat shock costs little. For a 10 m vehicle at Mach 8 and 30 km with a 10 mm edge radius and a span of at most 0.8 lengths:

| Shock | L/D with at least 20 m³ | L/D with a volumetric efficiency of at least 0.15 |
| --- | --- | --- |
| Round, one cone | 4.70 | 5.51 |
| Any shape, many cones | 4.81 | 5.68 |
| Flat over at least 40% of the span | 4.81 | 5.30 |
| Flat over at least 60% of the span | 4.81 | 5.29 |

Differences of 2 or 3% are within the scatter of the search and the error of the method, so do not read them as a gain. Always give an `edge_radius` here: with a sharp edge the optimizer picks a wide, straight front edge and promises up to 7% more, which a real, rounded edge takes away again. How accurate these shapes are is in [limits.md](../limits.md#osculating-cones).

## Round the leading edge

A real leading edge needs a radius: pass `edge_radius` (metres) to `optimize_waverider`, or call `blunt_leading_edge` on a surface. Its drag is within 3.5% of measured cylinders. The edge is assumed not to disturb the rest of the lower surface, so keep the radius much smaller than the vehicle is thick.

Rounding the edge costs lift-to-drag: about 8% for a 10 mm radius on a 10 m vehicle ([table](../limits.md#leakage-around-the-leading-edge)).

## Modules and their checks

| What it does | Module | Checked against |
| --- | --- | --- |
| Flow between a conical shock and its cone (Taylor-Maccoll) | `taylor_maccoll_solver`, `conical_flow_analyzer` | An independent integration |
| Lower surface from a leading edge: grid, STL, Pointwise segments | `leading_edge`, `waverider_geometry` | The exact stream function |
| Lower surface under a shock of any shape, from osculating cones | `osculating_cones` | The single cone and the wedge (exact), our marched 3D flow, size, pressures and forces of a NASA Mach 6 model (AIAA 98-0682) |
| Blunt leading edge of a given radius: shape, lift and drag | `blunt_leading_edge`, `aerodynamics` | Closed-form cylinder forces, cylinder tests at Mach 6.86 (NACA TN 3861), blunt waveriders from a NASA design code |
