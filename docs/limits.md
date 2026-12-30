# What HyPyRider leaves out, and what it costs

HyPyRider answers in milliseconds by using exact conical flow, flat-plate boundary layers and cylinder formulas. It is for finding and comparing shapes. It does not replace CFD or a wind tunnel for the final shape. This page lists what it cannot see, how large the error is, and where that number comes from.

"Ours" means HyPyRider compared with the source. The comparisons marked (test) run with the test suite.

## Lift and drag

| Compared with | Conditions | Ours |
| --- | --- | --- |
| Navier-Stokes solutions, [NASA-TM-109739](https://ntrs.nasa.gov/citations/19940029612) Fig. 5.14 (test) | Mach 4 design, -4 to 8° incidence | Lift within 8%, drag within 3% |
| Wind-tunnel model, same report Fig. 5.16 (test) | Same vehicle at Mach 3.5 to 4.63 | Lift at 4 and 8° within 5%, best L/D within 9% |
| Same (test) | Same vehicle at Mach 2.3 | Lift at 4 and 8° within 6%. It was 14 to 15% high before the leakage model |
| Wind-tunnel model, [AIAA 98-0682](https://ntrs.nasa.gov/citations/20040087268) Fig. 6 (test) | Mach 6, 0 to 9° | Lift within 12%, drag within 13%, for a different shape of the same size and lower angle |

No force data above Mach 6 was found for a waverider whose shape is published. There, HyPyRider is only checked against other design codes that use the same theory ([CR-189587](https://ntrs.nasa.gov/citations/19920015437), [CR-189586](https://ntrs.nasa.gov/citations/19920012972)).

| Left out | Size | Evidence |
| --- | --- | --- |
| Pressure leaking around the leading edge | Now modelled, see [below](#leakage-around-the-leading-edge). The model is within 3% (rms, 8% at worst) of our marched flows, which have no friction | [Cockrell, Huebner and Finley, NASA Langley](https://ntrs.nasa.gov/citations/20040111231) saw the shock stand off the edge, a little at the design Mach number and a lot at Mach 2.3 |
| Boundary layer pushing the flow outward (viscous interaction) | L/D 2% lower at Mach 14, 9% at Mach 16, 21% at Mach 25, for a 60 m vehicle. More at higher altitude | CR-189587, sections 6 and 7. It puts the start of the region that matters above Mach 16 and 140,000 ft for that length. A shorter vehicle has a thicker boundary layer for its size, so expect it sooner |
| Air chemistry | Small on forces below Mach 25 at low altitude | CR-189586, section 4, citing earlier work by the same group. HyPyRider's gas is perfect with constant specific heats |
| Rounded cap on the nose | At most 0.1% of the drag for a 5 mm radius on a 10 m vehicle at Mach 8, 1% for 20 mm | Our estimate: the whole drag of a hemisphere added on top |
| Friction of the flow around the edge | Not measured. The friction of the flow along the edge is included and is 1 to 4% of the drag | CR-189586 neglects both |

### Leakage around the leading edge

A waverider keeps its high pressure below because the shock meets the leading edge. `marching_euler` computes the flow around the whole cross section, both sides and the rounded edge, so it shows what escapes. It has no friction.

| Checked against | Result |
| --- | --- |
| Exact cone flow, Mach 4 and 8 (test) | Within 0.3% on a fine grid |
| Blunt delta wings in a Mach 9.6 tunnel, [NASA TN D-2708](https://ntrs.nasa.gov/citations/19650009678) Fig. 10 (test) | Inside the scatter of the measurements, around the edge and across the wing |
| [SU2](https://su2code.github.io), a separate CFD code without friction, on two waverider cases (test) | Lift and drag within 0.7% |

What it shows, for waveriders designed for Mach 4 to 10:

- **At the design Mach number almost nothing escapes.** Lift changes by -2 to +7% (+12% for one narrow Mach 4 shape). The gains come from suction where the flow turns over the edge, which friction would weaken.
- **Below it the shock is wider than the vehicle, and pressure escapes.** At half the design Mach number the lift is 0 to 20% lower at zero incidence and 7 to 26% lower at 4°. Narrow vehicles lose most.
- **The edge radius hardly matters for this.** From 1/1200 to 1/150 of the length, the lift ratio changes by at most 5%. A tunnel test agrees: three leading edges from sharp to very blunt gave the same lift curve at Mach 2.3 and 3.95, and only the drag rose ([NASA TN D-3634](https://ntrs.nasa.gov/citations/19660028010), Fig. 2).

What a blunter edge does cost is the planform cut off to round it, plus edge drag. Both were already counted. For a 10 m Mach 8 vehicle at 30 km:

| Edge radius | Lift | Drag | L/D |
| --- | --- | --- | --- |
| 5 mm | -2% | +3% | -5% |
| 10 mm | -4% | +5% | -8% |
| 20 mm | -8% | +8% | -15% |
| 40 mm | -15% | +16% | -27% |

`leakage_factors` is a fit to about 100 such runs, and `analyze` applies it below the design Mach number. It was not fitted to any measurement. It removes most of the error against the NASA model at Mach 2.3.

What stays open:

- **Our lift at Mach 4 is still 2 to 7% above NASA's CFD and tunnel data.** We used to put this down to leakage, but the marched flow shows none there. Their CFD shape was cut back at the edge by about 11 mm of its 251 mm half-span ([TM-109739](https://ntrs.nasa.gov/citations/19940029612), Fig. 5.3), which by our own numbers explains about 2.5% of the lift and 5% of L/D. The rest is unexplained. The exact shape is not published.
- **Friction.** A boundary layer thickens the edge. `tools/su2_cases.py` writes viscous SU2 cases for three edge radii to measure that.
- **Expansion upper surfaces.** The fit comes from freestream-aligned ones.

## Heating

| Left out or uncertain | Size | Evidence |
| --- | --- | --- |
| Laminar flight data | Ours is 9 to 25% low in flight at Mach 20 (test) | [NASA TM X-2335](https://ntrs.nasa.gov/citations/19710072408), Reentry F: a sharp-cone method gives "approximately 20 percent lower" values there too, and its method with a variable-entropy edge is still 10 to 15% low |
| Turbulent law | 0 to 13% low (test) | The same report: its integral method is 10 to 15% low, and the law used here agreed best |
| One low-density tunnel set | Ours is 16 to 40% above it at zero incidence, 10 to 16% at incidence | [NASA TN D-5450](https://ntrs.nasa.gov/citations/19690028226), p. 6: heating over that of a sphere rises slightly with Reynolds number, which laminar theory does not allow, and "reasons for this increase are not clear". Its two denser sets agree with ours within 13% |
| Sides of the blunt edge | 20% low to 13% high laminar, up to 23% high turbulent (test) | [NACA RM A55H31](https://ntrs.nasa.gov/citations/19930088843), [NASA TN D-3094](https://ntrs.nasa.gov/citations/19660002863) |
| Where the flow turns turbulent | Several times the heating between laminar and turbulent. It is an input | Our own runs. Compare both cases |
| Heating at incidence on a real waverider | Unknown. Cones are within 9% up to 20° (test) | No published data was found |

## Expansion upper surfaces

What limits the gain from an expansion surface:

- **Boundary layer.** The flow is inviscid with flat-plate friction on top. A thick boundary layer weakens the expansion: on short boattails with thick turbulent boundary layers at Mach 6, NASA TN D-2761 measured only about half of the inviscid suction (read from its Fig. 9). That is a severe case for a long vehicle, whose boundary layer is thinner relative to its length. With half the suction, the gains of 9% above fall to 3 to 5%. Resolving this needs viscous CFD.
- **Separation.** In the same report the flow left a two-dimensional surface descending at more than 12 degrees, at Mach 6. Separation is not modelled. `upper_angle` in the results is the steepest descent, and `limits={"upper_angle": (None, 12)}` keeps the optimizer below it. The shapes above reach 4 to 8 degrees.
- **No whole-vehicle test.** We found no published waverider with an expansion upper surface and force data. The two flow fields are checked separately.

## Inlets

Friction, starting and separation are estimates. The size of a separated region, transition and inlets that are not round are not attempted. See the `inlet_performance` docstring and the [guide](guide.md#busemann-inlet).
