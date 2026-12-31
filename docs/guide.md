# Guide

How to use each part of HyPyRider, and what to watch for. The [README](../README.md) shows what it can do, and [limits.md](limits.md) lists what the method leaves out.

Coordinates: x points downstream along the cone axis from the cone vertex, and the lower surface faces -y. Angles are in radians unless a name ends in `_deg`.

## Build a shape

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

## Optimize

Limit the size when you optimize. Lift-to-drag ratio alone barely depends on span, so without limits, shapes of very different span come out within 2% of each other (checked at Mach 8).

The upper surface is freestream-aligned unless you ask for an expansion surface with `optimize_waverider(..., expansion=True)` or `add_expansion_surface()`. For a 10 m vehicle at Mach 8 and 30 km (7 degree cone, turbulent, span at most 0.8 lengths), the optimizer finds:

| Limit | L/D, freestream-aligned | L/D, expansion |
| --- | --- | --- |
| Volume at least 20 m³ | 6.03 | 6.59 |
| Volumetric efficiency at least 0.15 | 5.95 | 6.51 |
| Volumetric efficiency at least 0.20 | 5.26 | no gain found |

These have the base at freestream pressure, the usual convention for comparing shapes. For a realistic base, pass `base_pressure_ratio=0.3` to `FlightCondition`. That is the estimate Cp = -1/M², within about 20% of X-15 flight data at Mach 4 and 5 (NASA TN D-6348) and Mach 6 tunnel data (NASA TN D-2761). `CD_base` reports the drag. L/D then falls to about 4.8 for the freestream-aligned shapes and 5.6 for the expansion shapes.

An expansion surface makes the vehicle thin, so limit `thickness` or `volume` too.

The limits of the expansion surface are in [limits.md](limits.md#expansion-upper-surfaces).

## Round the leading edge

A real leading edge needs a radius: pass `edge_radius` (metres) to `optimize_waverider`, or call `blunt_leading_edge` on a surface. Its drag is within 3.5% of measured cylinders. The edge is assumed not to disturb the rest of the lower surface, so keep the radius much smaller than the vehicle is thick.

## Fly away from the design point

`analyze(surface, condition, flow, alpha_deg)` gives lift and drag away from the design point, with `flow = OffDesignFlow(M_design, gamma, theta_s)`. `trim` finds the angle of attack for a given lift, or for the best L/D. Against NASA CFD of a Mach 4 waverider from -4 to 8 degrees, lift is within 8% and drag within 3%. Below the design Mach number, pressure leaks around the edge. `analyze` takes that off with a fast fit (`leakage=False` leaves it out). At Mach 2.3, lift is then within 6% of the tunnel data.

For a closer look at one shape, compute the leakage itself in about ten seconds:

```python
from hypyrider.leakage import leakage_from_march, smooth_blunt_waverider

blunt = smooth_blunt_waverider(sharp_surface, M_design, gamma, radius)
leakage_from_march(blunt, flow, M=4, alpha_deg=4)["lift"]  # lift over that without leakage
```

It needs a swept leading edge and an axial flow that stays supersonic, so it starts a little behind the nose. See [limits.md](limits.md#leakage-around-the-leading-edge).

To optimize for a whole flight, give the optimizer its legs:

```python
legs = [Leg(FlightCondition.at_altitude(M, h), distance) for M, h, distance in
        ((5, 24000, 1), (8, 30000, 3), (10, 33000, 2))]
best = optimize_waverider(design, cone_angle, length, legs=legs, limits=limits)
```

Each leg is flown at its best angle of attack, at a given `lift` or at a fixed `alpha_deg`, and the average L/D over the distance is maximized. The design Mach number and cone angle stay as you set them, so try a few.

### Will it hold that angle?

`trim` finds the angle that gives enough lift. It does not check that the vehicle stays there. `pitch` does:

```python
from hypyrider.stability import pitch

result = pitch(surface, condition, flow, alpha_deg=2.0, cg=(0.60, -0.03))
result["x_trim"]         # where the center of gravity must be to balance without flaps
result["x_neutral"]      # stable only if the center of gravity is ahead of this
result["static_margin"]  # x_neutral - x_cg, positive is stable
result["Cm_cg"]          # moment that a flap would have to cancel, positive nose-up
```

Positions are fractions of the length from the nose, x back and y up. `cg="centroid"` takes the center of the volume, as if the density were uniform. Without `cg`, it is placed where the vehicle balances.

Expect a waverider with a uniform density to be unstable. For the shapes in the table below, the center of the volume sits at 0.70 to 0.75 of the length and the neutral point at 0.56 to 0.66. Heavy parts must go forward, or [flaps](#add-flaps) and a control system must hold it. NASA measured its Mach 4 waveriders to be longitudinally unstable too, and names moving the center of gravity as one remedy ([TP-3559](https://ntrs.nasa.gov/citations/19960045290), section 8.2).

The optimizer can move the neutral point back, which costs little. For a 10 m vehicle at Mach 8 and 30 km (7 degree cone, turbulent, at least 10 m³, span at most 0.8 lengths):

| Neutral point at least | L/D | Volume |
| --- | --- | --- |
| no limit (it lands at 0.56) | 6.04 | 21.7 m³ |
| 0.62 | 5.97 | 14.3 m³ |
| 0.64 | 5.94 | 13.8 m³ |
| 0.66 | 5.87 | 11.9 m³ |

```python
best = optimize_waverider(design, cone_angle, length, cg=(0.60, -0.03),
                          limits={"volume": (10, None), "static_margin": (0.02, None)})
```

With `legs`, limits on `static_margin`, `x_trim`, `x_neutral` and `Cm_cg` hold on every leg. None of these shapes is both balanced and stable without flaps: `x_trim` lies 0.006 to 0.008 behind `x_neutral`. That gap is smaller than the error of the method, so treat them as neutral at best.

### Add flaps

A flap behind the base balances the vehicle, so the center of gravity no longer has to sit at one exact place:

```python
from hypyrider.flaps import Flap
from hypyrider.stability import trim_with_flap

flap = Flap(chord=0.1, inner=0.0, outer=1.0)  # over the length and the half-span
result = trim_with_flap(surface, condition, flow, flap, cg=(0.58, -0.02), lift=96000)
result["alpha_deg"], result["deflection_deg"]  # found together; positive is trailing edge down
result["static_margin"]                        # with the flap held still
result["flap_separation"]                      # True: do not trust the flap's loads
```

Give `alpha_deg` instead of `lift` to fix the angle, or neither for the best L/D. `analyze` and `pitch` take a `flap` too, held at its own `deflection_deg`. `trailing_edge` sets how high the trailing edge sits, from 0 (in line with the lower surface, the default) to 1 (level with the top). Coefficients stay on the planform area without flaps.

The 20 m³ vehicle of the first table at Mach 8 and 30 km, with a full-span flap of a tenth of its length, always at the lift of the plain vehicle (96 kN, L/D 6.03, volume 21.5 m³):

| Center of gravity | Flap | L/D | Static margin |
| --- | --- | --- | --- |
| 0.56 | 14.6° up | 5.79 | 0.007 |
| 0.58 | 3.9° up | 5.96 | 0.004 |
| 0.60 | 2.1° up | 5.98 | -0.010 |
| 0.62 | 0.7° up | 5.94 | -0.025 |
| 0.65 | 1.0° down | 5.78 | -0.047 |
| 0.70, uniform density | 3.1° down | 5.43 | -0.081 |

So the flap balances all of these, but it does not make an aft center of gravity stable. That still needs a control system that moves the flap all the time.

The optimizer can compare shapes as they fly, balanced by the flap. It is about ten times slower, 1 to 2 minutes for the default starts:

```python
best = optimize_waverider(design, cone_angle, length, cg=(0.60, -0.02), flap=Flap(0.1),
                          limits={"volume": (10, None), "static_margin": (0.02, None)})
```

For the same 10 m, Mach 8 vehicle, with a span of at most 0.8 lengths, this gives shapes that are balanced and stable by the full 0.02:

| Center of gravity | Volume at least | Static margin at least | L/D | Volume | Flap |
| --- | --- | --- | --- | --- | --- |
| 0.60 | 20 m³ | no limit (it lands at -0.005) | 5.85 | 20.0 m³ | 3.3° up |
| 0.60 | 10 m³ | 0.02 | 5.51 | 13.6 m³ | 11.1° up |
| 0.58 | 20 m³ | 0.02 | 5.15 | 20.1 m³ | 15.4° up |

A margin of 0.02 is about the error of the method. Some starting shapes cannot be balanced at all and lead nowhere, so keep several.

A flap never gets less than the base pressure on either face. With the default `base_pressure_ratio` of 1, one that turns away from the flow gains nothing from suction. How flaps compare with tests is in [limits.md](limits.md#flaps).

### Expansion upper surface off design

An expansion upper surface keeps its design-point expansion angle at other Mach numbers and at incidence (`off_design_upper_conditions`). Against the method of characteristics on the same wall, designed for Mach 8 and flown at Mach 4 to 12, the suction is 3% low to 11% high. At incidence it is exact only for a planar expansion.

## Heating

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

### Export to a heat-shield code

`export_case(folder, surface, M_design, trajectory)` writes that heating along a trajectory for a heat-shield code, with these limits in the `notes` of `case.json`. The format and its validator are in [interface/](../interface/README.md). Check a folder with `python interface/aerotherm.py check FOLDER`. Heating of a waverider away from its design point is an estimate; only cones have been compared with measurements there.

## Busemann inlet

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

## Every module and its check

| Capability | Module | Checked against |
| --- | --- | --- |
| Oblique shocks, isentropic relations | `oblique_shock_solver`, `isentropic_relations_solver` | Reference values |
| Flow between a conical shock and its cone (Taylor-Maccoll) | `taylor_maccoll_solver`, `conical_flow_analyzer` | An independent integration |
| Lower surface from a leading edge: grid, STL, Pointwise segments | `leading_edge`, `waverider_geometry` | The exact stream function |
| Pressure, lift and drag coefficients on a surface mesh | `lower_surface_pressure_solver` | Oblique shock at the leading edge |
| Lower-surface flow at other Mach numbers and incidence (estimate) | `off_design_flow` | NASA SP-3004 cone tables, oblique shock |
| Lift, drag with skin friction, volume and areas of the whole vehicle, at any Mach number and incidence | `aerodynamics` | Momentum balance, flat-plate friction laws, NASA CFD and tunnel data at Mach 2.3 to 6 |
| Pitching moment, center of pressure, neutral point and static margin | `aerodynamics`, `stability` | Angular momentum balance, exact cone tables (NASA SP-3007), SU2, NASA tunnel data at Mach 2.3 to 4.6 |
| Flaps: loads, moment, separation warning, and trim with angle of attack and flap together | `flaps`, `stability` | A flap at Mach 8 (NASA TN D-4308), elevons and ailerons of a waverider at Mach 2.3 to 4.6 (NASA TP-3559), a tail at Mach 5.4 to 10.6 (NASA TN D-6577) |
| Upper surface shaped by an expansion, as an option | `upper_surface` | Parabolic boattail of NACA TN 2972, Prandtl-Meyer flow, mass and momentum balance |
| Blunt leading edge of a given radius: shape, lift and drag | `blunt_leading_edge`, `aerodynamics` | Closed-form cylinder forces, cylinder tests at Mach 6.86 (NACA TN 3861), blunt waveriders from a NASA design code |
| Heating of the surfaces, the blunt edge and the nose: film coefficient and recovery enthalpy | `heating` | Cone tests at Mach 10.6, the Reentry F flight at Mach 20, swept-cylinder tests at Mach 4 and 8, exact boundary-layer solutions (NACA Report 1379), a NASA waverider design code |
| Heating along a trajectory, written as a folder for a heat-shield code | `aerotherm_export` | The interface validator, and a cone at up to 15 degrees incidence (NASA TN D-5450) |
| Flow around whole cross sections, marched downstream (no friction) | `marching_euler` | Exact cone flow, blunt delta wings at Mach 9.6 (NASA TN D-2708), SU2 |
| Pressure lost around the leading edge, computed and as a fast fit | `leakage` | The march, NASA tunnel data at Mach 2.3, sharp and blunt wings of NASA TN D-3634 |
| Shape optimization within limits (Nelder-Mead) | `optimizer` | CFD of a published Mach 4 waverider, two NASA design codes at Mach 5 to 25, and a global search |
| 1976 standard atmosphere to 86 km | `atmosphere` | The standard's own tables |
| Trajectories, given or integrated | `trajectory` | Allen and Eggers, NACA TR-1381 |
| Axisymmetric method of characteristics | `moc_solver`, `moc_mesh`, `point` | Exact conical flow, then the checks of `upper_surface` |
| Mach cone through the nose and wingtip | `mach_cone_vertex` | Its definition |
| Busemann inlet: wall and flow between two Mach numbers (inviscid, standalone) | `busemann_inlet` | NASA flowfield tables, published recoveries, conservation laws, a separate Euler solution |
| Busemann inlet with friction, a shortened front, starting limits and a separation warning (estimate) | `inlet_performance` | NACA wind-tunnel starting and separation data, four published shortened inlets, one published Mach 8 Navier-Stokes solution, exact laminar flat plate |
| Steady supersonic flow through an axisymmetric duct | `duct_march` | NASA CFD of a Mach 4 inlet, the Busemann solution |
| Velocity interpolation on a body-fitted grid | `metric_derivative_solver` | Its two methods agree |
