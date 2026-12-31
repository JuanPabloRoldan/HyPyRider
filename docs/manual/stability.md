[Manual](README.md)

# Stability

Where the center of gravity must sit for the vehicle to balance, and whether it returns by itself after a disturbance.

<img src="../images/stability.png" alt="The neutral point, balance point and center of volume on the vehicle, and the moment against angle of attack" width="100%">

The Mach 8 vehicle at 30 km and 1.5 degrees. Positions are fractions of the length from the nose. On the right, a line that falls means stable, and the vehicle balances where a line crosses zero.

## Check it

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

Expect a waverider with a uniform density to be unstable. For the shapes in the last table on this page, the center of the volume sits at 0.70 to 0.75 of the length and the neutral point at 0.56 to 0.66. Heavy parts must go forward, or [flaps](flaps.md) and a control system must hold it. NASA measured its Mach 4 waveriders to be longitudinally unstable too, and names moving the center of gravity as one remedy ([TP-3559](https://ntrs.nasa.gov/citations/19960045290), section 8.2).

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

## Modules and their checks

| What it does | Module | Checked against |
| --- | --- | --- |
| Pitching moment, center of pressure, neutral point and static margin | `aerodynamics`, `stability` | Angular momentum balance, exact cone tables (NASA SP-3007), SU2, NASA tunnel data at Mach 2.3 to 4.6 |
