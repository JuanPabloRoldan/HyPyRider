[Manual](README.md)

# Inlet

A Busemann inlet slows the air for an engine with little loss. It is designed on its own, not joined to a waverider.

<img src="../images/inlet.png" alt="Mach number inside a Busemann inlet" width="100%">

Friction costs a lot: at 28 km and with a 0.1 m exit radius, the same inlet keeps 60% of its total pressure.

## Design one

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

## Modules and their checks

| What it does | Module | Checked against |
| --- | --- | --- |
| Busemann inlet: wall and flow between two Mach numbers (inviscid, standalone) | `busemann_inlet` | NASA flowfield tables, published recoveries, conservation laws, a separate Euler solution |
| Busemann inlet with friction, a shortened front, starting limits and a separation warning (estimate) | `inlet_performance` | NACA wind-tunnel starting and separation data, four published shortened inlets, one published Mach 8 Navier-Stokes solution, exact laminar flat plate |
| Steady supersonic flow through an axisymmetric duct | `duct_march` | NASA CFD of a Mach 4 inlet, the Busemann solution |
