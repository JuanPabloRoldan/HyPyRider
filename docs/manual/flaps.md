[Manual](README.md)

# Flaps

A flap behind the base balances the vehicle, so the center of gravity no longer has to sit at one exact place.

<img src="../images/flaps.png" alt="A vehicle with its flap down, and the flap angle and lift-to-drag ratio against the center of gravity" width="100%">

The curves are for the 20 m³ vehicle in the first table on this page.

## Balance with a flap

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

The 20 m³ vehicle of the [upper surface table](upper-surface.md#shape-it) at Mach 8 and 30 km, with a full-span flap of a tenth of its length, always at the lift of the plain vehicle (96 kN, L/D 6.03, volume 21.5 m³):

| Center of gravity | Flap | L/D | Static margin |
| --- | --- | --- | --- |
| 0.56 | 14.6° up | 5.79 | 0.007 |
| 0.58 | 3.9° up | 5.96 | 0.004 |
| 0.60 | 2.1° up | 5.98 | -0.010 |
| 0.62 | 0.7° up | 5.94 | -0.025 |
| 0.65 | 1.0° down | 5.78 | -0.047 |
| 0.695, uniform density | 3.1° down | 5.43 | -0.081 |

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

A flap never gets less than the base pressure on either face. With the default `base_pressure_ratio` of 1, one that turns away from the flow gains nothing from suction. How flaps compare with tests is in [limits.md](../limits.md#flaps).

## Modules and their checks

| What it does | Module | Checked against |
| --- | --- | --- |
| Flaps: loads, moment, separation warning, and trim with angle of attack and flap together | `flaps`, `stability` | A flap at Mach 8 (NASA TN D-4308), elevons and ailerons of a waverider at Mach 2.3 to 4.6 (NASA TP-3559), a tail at Mach 5.4 to 10.6 (NASA TN D-6577) |
