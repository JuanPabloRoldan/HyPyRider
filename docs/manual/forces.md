[Manual](README.md)

# Forces

Lift, drag with skin friction, volume and areas of the whole vehicle, at the design point and away from it.

<img src="../images/off_design.png" alt="Lift, drag and lift-to-drag ratio against angle of attack at Mach 6, 8 and 10" width="100%">

A vehicle designed for Mach 8, at 30 km.

## Fly away from the design point

`analyze(surface, condition, flow, alpha_deg)` gives lift and drag away from the design point, with `flow = OffDesignFlow(M_design, gamma, theta_s)`. `trim` finds the angle of attack for a given lift, or for the best L/D. Against NASA CFD of a Mach 4 waverider from -4 to 8 degrees, lift is within 8% and drag within 3%. Below the design Mach number, pressure leaks around the edge. `analyze` takes that off with a fast fit (`leakage=False` leaves it out). The fit reaches down to half the design Mach number; below that you get an error. At Mach 2.3, lift is then within 6% of the tunnel data.

## Pressure that leaks around the edge

<img src="../images/leakage.png" alt="Pressure around the vehicle at the design Mach number and at half of it" width="100%">

The flow around the back of the Mach 8 vehicle at 2 degrees angle of attack, seen from behind. At Mach 4 it loses about 7% of the lift this way.

For a closer look at one shape, compute the leakage itself in about ten seconds:

```python
from hypyrider.leakage import leakage_from_march, smooth_blunt_waverider

blunt = smooth_blunt_waverider(sharp_surface, M_design, gamma, radius)
leakage_from_march(blunt, flow, M=4, alpha_deg=4)["lift"]  # lift over that without leakage
```

It needs a swept leading edge and an axial flow that stays supersonic, so it starts a little behind the nose. See [limits.md](../limits.md#leakage-around-the-leading-edge).

## Modules and their checks

| What it does | Module | Checked against |
| --- | --- | --- |
| Lift, drag with skin friction, volume and areas of the whole vehicle, at any Mach number and incidence | `aerodynamics` | Momentum balance, flat-plate friction laws, NASA CFD and tunnel data at Mach 2.3 to 6 |
| Lower-surface flow at other Mach numbers and incidence (estimate) | `off_design_flow` | NASA SP-3004 cone tables, oblique shock |
| Pressure lost around the leading edge, computed and as a fast fit | `leakage` | The march, NASA tunnel data at Mach 2.3, sharp and blunt wings of NASA TN D-3634 |
| Flow around whole cross sections, marched downstream (no friction) | `marching_euler` | Exact cone flow, blunt delta wings at Mach 9.6 (NASA TN D-2708), SU2 |
| Pressure, lift and drag coefficients on a surface mesh | `lower_surface_pressure_solver` | Oblique shock at the leading edge |
