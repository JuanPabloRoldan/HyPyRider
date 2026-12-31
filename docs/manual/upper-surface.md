[Manual](README.md)

# Upper surface

The top is normally straight along the flow. Shaping it with an expansion lowers the pressure there, which adds lift.

<img src="../images/expansion.png" alt="Pressure on a straight and on an expanding upper surface" width="100%">

Both vehicles are optimized for the same volumetric efficiency, with a sharp edge. The expansion raises L/D by 9%. With a thick boundary layer, expect 3 to 5% ([why](../limits.md#expansion-upper-surfaces)).

## Shape it

The upper surface is freestream-aligned unless you ask for an expansion surface with `optimize_waverider(..., expansion=True)` or `add_expansion_surface()`. For a 10 m vehicle at Mach 8 and 30 km (7 degree cone, turbulent, span at most 0.8 lengths), the optimizer finds:

| Limit | L/D, freestream-aligned | L/D, expansion |
| --- | --- | --- |
| Volume at least 20 m³ | 6.03 | 6.59 |
| Volumetric efficiency at least 0.15 | 5.95 | 6.51 |
| Volumetric efficiency at least 0.20 | 5.26 | no gain found |

These have the base at freestream pressure, the usual convention for comparing shapes. For a realistic base, pass `base_pressure_ratio=0.3` to `FlightCondition`. That is the estimate Cp = -1/M², within about 20% of X-15 flight data at Mach 4 and 5 (NASA TN D-6348) and Mach 6 tunnel data (NASA TN D-2761). `CD_base` reports the drag. L/D then falls to about 4.8 for the freestream-aligned shapes and 5.6 for the expansion shapes.

An expansion surface makes the vehicle thin, so limit `thickness` or `volume` too.

The limits of the expansion surface are in [limits.md](../limits.md#expansion-upper-surfaces).

## Away from the design point

An expansion upper surface keeps its design-point expansion angle at other Mach numbers and at incidence (`off_design_upper_conditions`). Against the method of characteristics on the same wall, designed for Mach 8 and flown at Mach 4 to 12, the suction is 3% low to 11% high. At incidence it is exact only for a planar expansion.

## Modules and their checks

| What it does | Module | Checked against |
| --- | --- | --- |
| Upper surface shaped by an expansion, as an option | `upper_surface` | Parabolic boattail of NACA TN 2972, Prandtl-Meyer flow, mass and momentum balance |
| Axisymmetric method of characteristics | `moc_solver`, `moc_mesh`, `point` | Exact conical flow, then the checks of `upper_surface` |
| Mach cone through the nose and wingtip | `mach_cone_vertex` | Its definition |
