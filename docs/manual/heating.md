[Manual](README.md)

# Heating

How much heat reaches each part of the vehicle, at one condition or along a whole flight.

<img src="../images/heating.png" alt="Heat flux on the upper and lower surfaces, and against time along a glide" width="100%">

The glide is an example, not a real mission.

## At one condition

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

## Along a flight

`entry_trajectory` integrates a glide or entry in the standard atmosphere, and `trajectory_from_table` takes a known one. Both are in `hypyrider.trajectory`.

## Export to a heat-shield code

`export_case(folder, surface, M_design, trajectory)` writes that heating along a trajectory for a heat-shield code, with these limits in the `notes` of `case.json`. The format and its validator are in [interface/](../../interface/README.md). Check a folder with `python interface/aerotherm.py check FOLDER`. Heating of a waverider away from its design point is an estimate; only cones have been compared with measurements there.

## Modules and their checks

| What it does | Module | Checked against |
| --- | --- | --- |
| Heating of the surfaces, the blunt edge and the nose: film coefficient and recovery enthalpy | `heating` | Cone tests at Mach 10.6, the Reentry F flight at Mach 20, swept-cylinder tests at Mach 4 and 8, exact boundary-layer solutions (NACA Report 1379), a NASA waverider design code |
| Heating along a trajectory, written as a folder for a heat-shield code | `aerotherm_export` | The interface validator, and a cone at up to 15 degrees incidence (NASA TN D-5450) |
| Trajectories, given or integrated | `trajectory` | Allen and Eggers, NACA TR-1381 |
| 1976 standard atmosphere to 86 km | `atmosphere` | The standard's own tables |
