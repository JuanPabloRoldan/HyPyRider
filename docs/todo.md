# To do

Known problems and missing pieces, from an audit on 31 December 2026. [limits.md](limits.md) says how accurate HyPyRider is and what it leaves out; this page says what could be done about it. Delete an item in the pull request that finishes it, and add what you find.

Unless an item says otherwise, its numbers are for the vehicle of the [quick start](../README.md#quick-start): 10 m, Mach 8, 30 km, 7° cone, 10 mm edge.

## Bugs

- [ ] **Lift turns negative far below the design Mach number.** `leakage_factors` is a fit to runs at 0.5 to 1.25 times the design Mach number, but nothing stops it outside them. At zero incidence it multiplies the lift by 0.87 at Mach 3, 0.39 at Mach 2 and -0.94 at Mach 1.5. `analyze` then gives negative lift without a warning, and `trim` and optimizer legs use it. *Done when* it raises an error outside the range of its runs, or new runs cover it.
- [ ] **A wrong Mach number or gas goes unnoticed.** `analyze` and `heating` without a `flow` hold only at the design point, but do not check that the condition is the design point. At Mach 5 the vehicle gets a lift coefficient of -0.009 instead of 0.043. With `gamma=1.2` it gets a plausible L/D of 5.86. A `flow` made for another vehicle is accepted too, and `export_case` with `M_design=6` writes film coefficients 12% too low on average. *Done when* the surface remembers its design Mach number and gamma, and a mismatch raises an error.
- [ ] **Friction and heating use different turbulent laws.** Heating changes to Schultz-Grunow's law above a Reynolds number of 10 million, while friction keeps the 1/5-power law. That is 3% lower at 10 million and 13% lower at 100 million, so drag may be too low for long vehicles or low altitudes. *Done when* both use one law, checked against flat-plate data at high Reynolds number.

## Accuracy to check

- [ ] **Forces above Mach 6.** The largest gap. The US Navy measured forces, pressures and heating on a blunt-edged waverider at Mach 10, 14 and 16.5 ([Kammeyer and Gillum, NSWCDD/TR-93/198, 1994](https://apps.dtic.mil/sti/pdfs/ADA279658.pdf)). The report gives its overall size but no coordinates, so the shape has to be redrawn from its figures and its design paper. *Done when* a test compares lift, drag and moment with it.
- [ ] **Lift at Mach 4, 2 to 7% above NASA's data.** Cutting back the edge explains about 2.5% ([limits](limits.md#leakage-around-the-leading-edge)). Friction is the open question.
- [ ] **What friction does to leakage.** The viscous SU2 cases from `tools/su2_cases.py` still need fine-grid results. *Done when* their effect on lift is in limits.md, or in `leakage_factors` if it is large enough to matter.
- [ ] **Center of pressure at Mach 6.** Too far aft against the model of AIAA 98-0682 ([limits](limits.md#pitching-moment-and-stability)). Its report does not give the height of the moment reference point. A second model with moments above Mach 5 would tell its error from ours; the Navy report above has them.
- [ ] **Flap loads.** Up to 22% low on a tail at Mach 5 to 11, and up to 37% high on elevons ([limits](limits.md#flaps)). No waverider flap data above Mach 4.63 was found.
- [ ] **Heating of a real waverider.** Only cones, cylinders and a flight cone have been compared. The Navy report above has heating on a waverider. The same gap holds for osculating-cone shapes.
- [ ] **Expansion upper surface on a whole vehicle.** Only the flow over a boattail is checked. A viscous CFD run would show how much of the 9% gain in L/D survives. The leakage fit has no runs with such a surface either, and `marching_euler` refuses one.
- [ ] **Osculating cones with an expansion surface.** `optimize_waverider(osculating=True, expansion=True)` runs, and from one start found an L/D of 5.83 with the expansion in use. No test covers the pair, and a short search can miss the gain and return a straight upper surface.

## Missing capabilities

Roughly in the order they would help a vehicle design.

- [ ] **A closed STL.** `write_stl` saves the lower surface and the edge. An expansion upper surface goes to a second file, a straight one to none, and the base and flaps are never saved. CFD meshing and printing need one watertight body.
- [ ] **Wall temperature from a heat balance.** One `T_wall`, 1000 K by default, is used everywhere. If the wall only radiates its heat away (emissivity 0.85), our own heating puts the lower surface at 1100 to 1460 K and the nose near 2150 K. It matters for drag: L/D is 5.0 with a 500 K wall and 5.9 with 1500 K.
- [ ] **Heating as a limit in the optimizer.** A sharper edge always wins on L/D: 5.8 at 2 mm against 5.3 at 20 mm. But its nose gets about 2400 K instead of 2030 K, by the same heat balance. The optimizer cannot weigh that, and the edge radius is not one of its variables.
- [ ] **Cone angle as a variable.** The user picks it, and it matters: the best L/D goes from 5.20 at 5° to 5.51 at 7° and 5.26 at 9°. For now, run the optimizer at several angles.
- [ ] **Inlet on the vehicle.** `busemann_inlet` designs a round inlet alone, at one Mach number and no incidence. It needs the flow under the vehicle as its entry, inlets that are not round, and performance away from the design point.
- [ ] **Engine and nozzle.** Without thrust there is no cruise balance or range, and the nozzle's push on the pitching moment is missing.
- [ ] **Packing and mass.** The center of gravity is an input or the centroid of the volume. Payload, fuel, structure and heat shield would fix it.
- [ ] **Flights that use the vehicle's own forces.** `entry_trajectory` takes a constant L/D, ballistic coefficient and angle of attack.
- [ ] **Flap heating and separated flow.** `flap_separation` only warns. Expect far more heating on a flap than ahead of it ([limits](limits.md#flaps)).
- [ ] **Roll, yaw and damping.** Only pitch is covered, and only its static part.
- [ ] **Hot air.** The gas is perfect with constant specific heats everywhere. Specific heats that vary with temperature would be the first step.
- [ ] **A warning at high altitude.** Viscous interaction is left out, and nothing says when a condition is far enough up for it to matter ([limits](limits.md#lift-and-drag)).

## Heat-shield link

- [ ] **Read one exported case in the heat-shield code.** Our validator accepts them, but the other side has not read one yet.
- [ ] **Bring results back.** [interface/](../interface/README.md) proposes `response.csv` and `summary.csv`; nothing reads or writes them. Wear of the leading edge could then change the shape, its forces and its heating along a flight.

## Housekeeping

- [ ] **`interface/README.md` is out of date.** It says that neither code writes the format, and names a test file and an example that are not in this repository.
- [ ] **Two sentences in limits.md point nowhere.** "The gains of 9% above" and "the shapes above", under expansion upper surfaces, mean a table that is now in the [manual](manual/upper-surface.md).
- [ ] **Typed-in ranges.** The accuracy ranges in `accuracy.png` are copied by hand into `examples/docs_images.py`, so they can drift from the tests.
- [ ] **One Python version in CI.** Only 3.12 is tested, although newer versions are allowed. The dependencies in `pyproject.toml` have no lowest versions.
- [ ] **Modules that nothing uses.** No other module or example uses `metric_derivative_solver`, and `moc_mesh` and `lower_surface_pressure_solver` serve one example each. Keep them on purpose or remove them.
