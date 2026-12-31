[Manual](README.md)

# Optimize

The optimizer moves the leading edge until the lift-to-drag ratio, or any other result you choose, stops improving.

<p align="center"><img src="../images/optimizer.gif" alt="The vehicle changing shape as the optimizer raises its lift-to-drag ratio" width="85%"></p>

A 10 m vehicle at Mach 8 and 30 km with a 10 mm edge radius. Its volumetric efficiency is kept above 0.15 and its span below 0.8 lengths.

## Run it

```python
import numpy as np
from hypyrider.aerodynamics import FlightCondition
from hypyrider.optimizer import optimize_waverider

design = FlightCondition.at_altitude(8, 30000)
best = optimize_waverider(design, cone_angle=np.radians(7), length=10,
                          limits={"volumetric_efficiency": (0.15, None), "span_to_length": (None, 0.8)})
best.performance["L_D"], best.surface
```

Limit the size when you optimize. Lift-to-drag ratio alone barely depends on span, so without limits, shapes of very different span come out within 2% of each other (checked at Mach 8).

It can also shape the [upper surface](upper-surface.md), keep the vehicle [stable](stability.md) and compare shapes [balanced by a flap](flaps.md).

## Optimize for a whole flight

Give the optimizer the legs of the flight (`Leg` is in `hypyrider.optimizer`):

```python
legs = [Leg(FlightCondition.at_altitude(M, h), distance) for M, h, distance in
        ((5, 24000, 1), (8, 30000, 3), (10, 33000, 2))]
best = optimize_waverider(design, cone_angle, length, legs=legs, limits=limits)
```

Each leg is flown at its best angle of attack, at a given `lift` or at a fixed `alpha_deg`, and the average L/D over the distance is maximized. The design Mach number and cone angle stay as you set them, so try a few.

## Modules and their checks

| What it does | Module | Checked against |
| --- | --- | --- |
| Shape optimization within limits (Nelder-Mead) | `optimizer` | CFD of a published Mach 4 waverider, two NASA design codes at Mach 5 to 25, and a global search |
