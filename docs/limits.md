# What HyPyRider leaves out, and what it costs

HyPyRider answers in milliseconds by using exact conical flow, flat-plate boundary layers and cylinder formulas. It is for finding and comparing shapes. It does not replace CFD or a wind tunnel for the final shape. This page lists what it cannot see, how large the error is, and where that number comes from.

"Ours" means HyPyRider compared with the source. The comparisons marked (test) run with the test suite.

## Lift and drag

| Compared with | Conditions | Ours |
| --- | --- | --- |
| Navier-Stokes solutions, [NASA-TM-109739](https://ntrs.nasa.gov/citations/19940029612) Fig. 5.14 (test) | Mach 4 design, -4 to 8° incidence | Lift within 8%, drag within 3% |
| Wind-tunnel model, same report Fig. 5.16 (test) | Same vehicle at Mach 3.5 to 4.63 | Lift at 4 and 8° within 5%, best L/D within 9% |
| Same (test) | Same vehicle at Mach 2.3 | Lift at 4 and 8° within 6%. It was 14 to 15% high before the leakage model |
| Wind-tunnel model, [AIAA 98-0682](https://ntrs.nasa.gov/citations/20040087268) Fig. 6 (test) | Mach 6, 0 to 9° | Lift within 3%, drag within 3%, for the model redrawn from its figures, see [below](#osculating-cones) |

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

`leakage_factors` is a fit to about 100 such runs, and `analyze` applies it below the design Mach number. It was not fitted to any measurement. It removes most of the error against the NASA model at Mach 2.3. Below half the design Mach number, or for a vehicle so narrow that the gap to the shock is larger than in those runs, `analyze` gives an error, because nothing was run there (`leakage=False` leaves the leakage out).

What stays open:

- **Our lift at Mach 4 is still 2 to 7% above NASA's CFD and tunnel data.** We used to put this down to leakage, but the marched flow shows none there. Their CFD shape was cut back at the edge by about 11 mm of its 251 mm half-span ([TM-109739](https://ntrs.nasa.gov/citations/19940029612), Fig. 5.3), which by our own numbers explains about 2.5% of the lift and 5% of L/D. The rest is unexplained. The exact shape is not published.
- **Friction.** A boundary layer thickens the edge. `tools/su2_cases.py` writes viscous SU2 cases for three edge radii to measure that.
- **Expansion upper surfaces.** The fit comes from freestream-aligned ones.

## Osculating cones

The method treats each strip of the vehicle by itself. Where the shock changes from flat to curved, neighbouring strips have different pressures, and the real flow evens them out sideways.

| Compared with | Conditions | Ours |
| --- | --- | --- |
| One cone, or a wedge (test) | A round shock, and a flat one | The same |
| Our marched flow, no friction (one shape is a test) | Seven shapes for Mach 4 to 10, at the design point | Lift 0 to 6% too high, drag 1 to 5% too high, center of pressure within 0.006. Pressure at the base mostly within 10%, 24% off at worst (Mach 4) |
| Same | Three of them at 4°, and at 0.6 times the design Mach number | Lift up to 6% too high at 4°. Below the design Mach number, `leakage_factors` is within 2% on lift and 4% on drag, although it was fitted to single cones |
| Mach 6 tunnel model, [AIAA 98-0682](https://ntrs.nasa.gov/citations/20040087268) (test) | 0 to 9° | Lift and drag within 3%. Pressure at nine taps 13% low to 2% high, and within 5% of the design code of the model |

- **Published accuracy.** [Chauffour's thesis](https://hdl.handle.net/1903/1829) (University of Maryland, 2004) compares osculating-cone designs at Mach 3 to 15 with Euler solutions: lift and drag within 0.5% without a pressure correction, with the pressure differences between strips mattering below about Mach 4 to 5. Its shapes are not given in numbers, so we could not repeat them. The larger differences above are for our own shapes and solver, which also rounds the edge.
- **The Mach 6 model is redrawn, not given.** We read its front view and planform from drawings and bent the shock until both fitted. The planform area then came out 2% larger and the volumetric efficiency within 2% of the published values. Its upper surface is our guess between the drawn nose and base.
- **How flat the shock really is.** In the marched flow under a shock drawn flat over half the span, the air within 1 m of the centerline moves sideways by less than 0.4°, against 1.9° under a single cone. The shock itself lies about 11% higher in the middle than drawn. Most of that comes from starting the march 1 m behind the nose. Allowing for it leaves about 4%. An inlet needs a check with full CFD.
- **Not possible.** A shock that curves the other way (hollow side down) needs converging flow instead of cones and is refused.

## Pitching moment and stability

Positions are fractions of the vehicle length. None of the measurements were used to fit anything.

| Compared with | Conditions | Ours |
| --- | --- | --- |
| Angular momentum of the flow through the base (test) | Mach 8, design point, no friction | Moment within 0.2% |
| Exact flow over cones, [NASA SP-3007](https://ntrs.nasa.gov/citations/19640015103) Table 2 (test) | Marched flow, 10° cone at 2° incidence, Mach 4 and 8 | Lift slope within 2%, center of pressure within 0.002 |
| SU2, a separate CFD code without friction (test) | Mach 8 waverider at Mach 8 and 4, 0 to 4° | Center of pressure: marched flow within 0.001, fast method within 0.01 |
| Wind-tunnel model, [NASA TP-3559](https://ntrs.nasa.gov/citations/19960045290) Fig. 27 (test) | Mach 4 design at Mach 2.3 to 4.63, 4 and 8° | Center of pressure within 0.01, neutral point within 0.016 |
| Wind-tunnel model, [AIAA 98-0682](https://ntrs.nasa.gov/citations/20040087268) Fig. 6 (test) | Mach 6, 0 to 9° | Center of pressure 0.045 to 0.055 too far aft, or about 0.02 if the reference point lies 0.15 lengths below the nose |

The Mach 6 report takes moments about the nose but does not give the height of that point, and 0.15 lengths is only our guess, near its balance. Redrawing the model with [osculating cones](#osculating-cones) did not close this gap, so the shape is not the reason for it. We cannot tell the reference point and an error of ours apart. The moment changes with the normal force about as measured (0.67 against 0.63). The shape of the Mach 4 model is not published either; ours has the same size, cone and volume.

| Left out or uncertain | Size | Evidence |
| --- | --- | --- |
| Air flowing sideways around the body at incidence | On a whole cone our lift slope is 5% (Mach 12) to 28% (Mach 4, 7.5° cone) too steep (test). On waveriders the sharp edges hold most of the flow in, and lift agrees much better, see above | NASA SP-3007, exact to first order in incidence |
| Leakage moving the center of pressure | 0.003 to 0.013 forward at 0.6 times the design Mach number, 0.006 aft at most at and above it. `leakage_from_march` gives it as `shift` for one shape; `analyze` leaves it out | Our marched flows of three shapes |
| Hot-air chemistry | The nose-up moment of the first Shuttle entry was off by about 0.03, on a blunt vehicle at much higher speed. We have no number for a waverider | [NASA study of the Shuttle's trim](https://ntrs.nasa.gov/citations/19970009643) |
| Engine, nozzle, pitch damping, roll and yaw | Not modelled. Flaps are, see [below](#flaps) | TP-3559, section 8 |
| Above Mach 6 | No measured moment of a waverider was found | |

A static margin smaller than about 0.02 is inside these errors.

## Flaps

Each strip of a flap turns the flow ahead of it through a shock or an expansion. Nothing was fitted to these measurements.

| Compared with | Conditions | Ours |
| --- | --- | --- |
| Flap on a plate, [NASA TN D-4308](https://ntrs.nasa.gov/citations/19680007907) Fig. 9 (test) | Mach 8, 20 and 30°, no separation | Pressure within 5%. With some separation the measured peak was up to 58% above the shock value |
| Ailerons of a waverider, [NASA TP-3559](https://ntrs.nasa.gov/citations/19960045290) Fig. 43 (test) | Mach 2.3 to 4.63, 20° down | Moment 1 to 18% low |
| Its elevons, behind the thick middle of the base (test) | Same | Moment 1 to 37% high, worst at 8° incidence |
| Tail of an all-body aircraft, [NASA TN D-6577](https://ntrs.nasa.gov/citations/19720002396) Fig. 8 (test) | Mach 5.4 to 10.6, 6.5 and 15° up | Moment 14 to 22% low. The tail is taken to be alone in the freestream |

So give a flap at least a third more power than the calculation asks for. The waverider comparison uses a shape of the same size and cone, without the canopy and engine of the model, and flap chords scaled from a drawing. No test of a flap on a waverider above Mach 4.63 was found.

| Left out or uncertain | Size | Evidence |
| --- | --- | --- |
| Separation ahead of the flap | Not in the loads; `flap_separation` warns. Turbulent flow holds to 12.5° at Mach 1.6 and 24° at Mach 4. The value at Mach 4 is kept above that, which is cautious. Laminar flow separates after a degree or two | [NASA Memo 1-21-59A](https://ntrs.nasa.gov/citations/19980230682) Figs. 9 and 11, TN D-4308 Fig. 28. How large the separated region gets needs CFD or a test |
| Heating of the flap | Not modelled. Expect far more than on the surface ahead of it | [NASA TN D-5899](https://ntrs.nasa.gov/citations/19700023517): with transitional separation, the peak behind reattachment was about twice what turbulent theory gives |
| Flow around the ends of a flap, hinge gaps, thick boundary layers | Not separated from the differences above | |
| Hot-air chemistry | See the Shuttle's trim above: its body flap had to deflect twice as far as planned | [NASA study of the Shuttle's trim](https://ntrs.nasa.gov/citations/19970009643) |

## Heating

| Left out or uncertain | Size | Evidence |
| --- | --- | --- |
| Laminar flight data | Ours is 9 to 25% low in flight at Mach 20 (test) | [NASA TM X-2335](https://ntrs.nasa.gov/citations/19710072408), Reentry F: a sharp-cone method gives "approximately 20 percent lower" values there too, and its method with a variable-entropy edge is still 10 to 15% low |
| Turbulent law | 0 to 13% low (test) | The same report: its integral method is 10 to 15% low, and the law used here agreed best |
| One low-density tunnel set | Ours is 16 to 40% above it at zero incidence, 10 to 16% at incidence | [NASA TN D-5450](https://ntrs.nasa.gov/citations/19690028226), p. 6: heating over that of a sphere rises slightly with Reynolds number, which laminar theory does not allow, and "reasons for this increase are not clear". Its two denser sets agree with ours within 13% |
| Sides of the blunt edge | 20% low to 13% high laminar, up to 23% high turbulent (test) | [NACA RM A55H31](https://ntrs.nasa.gov/citations/19930088843), [NASA TN D-3094](https://ntrs.nasa.gov/citations/19660002863) |
| Where the flow turns turbulent | Several times the heating between laminar and turbulent. It is an input | Our own runs. Compare both cases |
| Heating at incidence on a real waverider | Unknown. Cones are within 9% up to 20° (test) | No published data was found |
| Heating on [osculating-cone](#osculating-cones) shapes | Unknown. The method is the same as for one cone, and a round shock gives the same heating as one cone within 0.5% (test). Sideways flow between strips, which could thin or thicken the boundary layer, is left out | We compared no heating measurement or CFD for such a shape |

## Expansion upper surfaces

What limits the gain from an expansion surface:

- **Boundary layer.** The flow is inviscid with flat-plate friction on top. A thick boundary layer weakens the expansion: on short boattails with thick turbulent boundary layers at Mach 6, NASA TN D-2761 measured only about half of the inviscid suction (read from its Fig. 9). That is a severe case for a long vehicle, whose boundary layer is thinner relative to its length. With half the suction, the gains of 9% above fall to 3 to 5%. Resolving this needs viscous CFD.
- **Separation.** In the same report the flow left a two-dimensional surface descending at more than 12 degrees, at Mach 6. Separation is not modelled. `upper_angle` in the results is the steepest descent, and `limits={"upper_angle": (None, 12)}` keeps the optimizer below it. The shapes above reach 4 to 8 degrees.
- **No whole-vehicle test.** We found no published waverider with an expansion upper surface and force data. The two flow fields are checked separately.

## Inlets

Friction, starting and separation are estimates. The size of a separated region, transition and inlets that are not round are not attempted. See the `inlet_performance` docstring and the [manual](manual/inlet.md).
