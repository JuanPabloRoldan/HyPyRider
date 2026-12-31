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

## Round the leading edge

A real leading edge needs a radius: pass `edge_radius` (metres) to `optimize_waverider`, or call `blunt_leading_edge` on a surface. Its drag is within 3.5% of measured cylinders. The edge is assumed not to disturb the rest of the lower surface, so keep the radius much smaller than the vehicle is thick.

Rounding the edge costs lift-to-drag: about 8% for a 10 mm radius on a 10 m vehicle ([table](../limits.md#leakage-around-the-leading-edge)).

## Modules and their checks

| What it does | Module | Checked against |
| --- | --- | --- |
| Flow between a conical shock and its cone (Taylor-Maccoll) | `taylor_maccoll_solver`, `conical_flow_analyzer` | An independent integration |
| Lower surface from a leading edge: grid, STL, Pointwise segments | `leading_edge`, `waverider_geometry` | The exact stream function |
| Blunt leading edge of a given radius: shape, lift and drag | `blunt_leading_edge`, `aerodynamics` | Closed-form cylinder forces, cylinder tests at Mach 6.86 (NACA TN 3861), blunt waveriders from a NASA design code |
