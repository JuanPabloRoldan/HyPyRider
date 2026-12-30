# What HyPyRider leaves out, and what it costs

HyPyRider answers in milliseconds by using exact conical flow, flat-plate boundary layers and cylinder formulas. It is for finding and comparing shapes. It does not replace CFD or a wind tunnel for the final shape. This page lists what it cannot see, how large the error is, and where that number comes from.

"Ours" means HyPyRider compared with the source. The comparisons marked (test) run with the test suite.

## Lift and drag

| Compared with | Conditions | Ours |
| --- | --- | --- |
| Navier-Stokes solutions, [NASA-TM-109739](https://ntrs.nasa.gov/citations/19940029612) Fig. 5.14 (test) | Mach 4 design, -4 to 8° incidence | Lift within 8%, drag within 3% |
| Wind-tunnel model, same report Fig. 5.16 (test) | Same vehicle at Mach 3.5 to 4.63 | Lift at 4 and 8° within 5%, best L/D within 9% |
| Same (test) | Same vehicle at Mach 2.3 | Lift 10 to 18% high |
| Wind-tunnel model, [AIAA 98-0682](https://ntrs.nasa.gov/citations/20040087268) Fig. 6 (test) | Mach 6, 0 to 9° | Lift within 12%, drag within 13%, for a different shape of the same size and lower angle |

No force data above Mach 6 was found for a waverider whose shape is published. There, HyPyRider is only checked against other design codes that use the same theory ([CR-189587](https://ntrs.nasa.gov/citations/19920015437), [CR-189586](https://ntrs.nasa.gov/citations/19920012972)).

| Left out | Size | Evidence |
| --- | --- | --- |
| Pressure leaking around the leading edge | At the design point about 7% of the lift and 5% of L/D at Mach 4. More at lower Mach numbers: 10 to 18% of the lift at Mach 2.3 for a Mach 4 design | [Cockrell, Huebner and Finley, NASA Langley](https://ntrs.nasa.gov/citations/20040111231): the shock stands slightly off the edge even at the design point, because of the edge radius and boundary layer, and "The resulting flow spillage leads to a slight lift loss and drag increase". TM-109739 reports a large gap at Mach 2.3. The sizes are the differences between their CFD or tests and ours |
| Boundary layer pushing the flow outward (viscous interaction) | L/D 2% lower at Mach 14, 9% at Mach 16, 21% at Mach 25, for a 60 m vehicle. More at higher altitude | CR-189587, sections 6 and 7. It puts the start of the region that matters above Mach 16 and 140,000 ft for that length. A shorter vehicle has a thicker boundary layer for its size, so expect it sooner |
| Air chemistry | Small on forces below Mach 25 at low altitude | CR-189586, section 4, citing earlier work by the same group. HyPyRider's gas is perfect with constant specific heats |
| Rounded cap on the nose | At most 0.1% of the drag for a 5 mm radius on a 10 m vehicle at Mach 8, 1% for 20 mm | Our estimate: the whole drag of a hemisphere added on top |
| Friction of the flow around the edge | Not measured. The friction of the flow along the edge is included and is 1 to 4% of the drag | CR-189586 neglects both |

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
