<p align="center">
  <img src="docs/images/hero.png" alt="An optimized waverider under its conical shock, coloured by heat flux" width="100%">
</p>

<p align="center">
  <a href="https://github.com/JuanPabloRoldan/HyPyRider/actions/workflows/tests.yml"><img src="https://github.com/JuanPabloRoldan/HyPyRider/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-257de0" alt="Python 3.12 or newer">
</p>

HyPyRider (**Hy**personic **Py**thon wave**Rider**) designs vehicles that ride their own shock wave. Give it a Mach number, an altitude and your limits. In seconds it finds the shape with the best lift-to-drag ratio, then works out its lift, drag and heating.

It is a fast tool for finding and comparing shapes, not a replacement for full CFD. It is all Python, built on NumPy, SciPy and pandas, and needs no commercial software. HyPyRider computed the vehicles, flows and curves in every picture here.

**[Capabilities](#what-it-can-do) · [Quick start](#quick-start) · [Accuracy](#how-accurate-it-is) · [Guide](docs/guide.md) · [Limits](docs/limits.md)**

## What it can do

```mermaid
flowchart LR
    A["Mach, altitude,<br>your limits"] --> B["Shape<br>from a cone's flow"]
    B --> C["Lift, drag,<br>volume"]
    C -- "optimizer" --> B
    C --> D["Other speeds<br>and angles"]
    C --> E["Heating<br>along a flight"]
    B --> G["STL for CAD<br>and meshing"]
    E --> F["Files for a<br>heat-shield code"]
```

| | You can | Checked against |
| --- | --- | --- |
| **Shape** | Build a waverider from any leading edge, sharp or rounded, and save it as STL | Exact stream function, NASA design code |
| **Optimize** | Find the best shape within limits on volume, span, thickness and more, at one condition or over a whole flight | Two NASA design codes, a global search |
| **Forces** | Get lift, drag with skin friction, pressure leaking around the edge, and trim at other Mach numbers and angles of attack | NASA CFD and wind tunnels, Mach 2.3 to 6 |
| **Stability** | Find the center of pressure and how far forward the center of gravity must be, and let the optimizer limit both | Exact cone tables, SU2, NASA wind tunnel at Mach 2.3 to 4.6 |
| **Flaps** | Balance the vehicle with flaps, find the flap angle and angle of attack together, and optimize shapes as they fly | NASA wind tunnels: a flap at Mach 8, waverider elevons at Mach 2.3 to 4.6, a tail at Mach 5.4 to 10.6 |
| **Heating** | Map heating on the surfaces, leading edge and nose, laminar or turbulent | Wind tunnels at Mach 4 to 10.6, a Mach 20 flight |
| **Flight** | Fly a glide or entry in the standard atmosphere and export the heating history | NACA entry theory, the standard's tables |
| **Upper surface** | Shape the top with an expansion for a better lift-to-drag ratio | Published boattail, conservation laws |
| **Inlet** | Design a Busemann inlet, with friction, starting limits and a shortened front (standalone, not yet joined to a vehicle) | NASA flowfield tables, wind tunnels, a Navier-Stokes solution |

The [guide](docs/guide.md) shows how to use each one and lists every module with its check.

### Turn a shock wave into a vehicle

<img src="docs/images/how_it_works.png" alt="Three steps: solve the flow around a cone, trace streamlines from a leading edge, keep the shape" width="100%">

### Search for the best shape

<p align="center"><img src="docs/images/optimizer.gif" alt="The vehicle changing shape as the optimizer raises its lift-to-drag ratio" width="85%"></p>

A 10 m vehicle at Mach 8 and 30 km with a 10 mm edge radius. Its volumetric efficiency is kept above 0.15 and its span below 0.8 lengths.

### See where it gets hot

<img src="docs/images/heating.png" alt="Heat flux on the upper and lower surfaces, and against time along a glide" width="100%">

The heating history can be [exported](docs/guide.md#export-to-a-heat-shield-code) for a heat-shield code. The glide is an example, not a real mission.

### Fly it at other speeds and angles

<img src="docs/images/off_design.png" alt="Lift, drag and lift-to-drag ratio against angle of attack at Mach 6, 8 and 10" width="100%">

The same vehicle, designed for Mach 8, at 30 km.

### Shape the upper surface

<img src="docs/images/expansion.png" alt="Pressure on a straight and on an expanding upper surface" width="100%">

Both vehicles are optimized for the same volumetric efficiency, with a sharp edge. An expansion lowers the pressure on top and raises L/D by 9%. With a thick boundary layer, expect 3 to 5% ([why](docs/limits.md#expansion-upper-surfaces)).

### Design an inlet

<img src="docs/images/inlet.png" alt="Mach number inside a Busemann inlet" width="100%">

Friction costs a lot: at 28 km and with a 0.1 m exit radius, the same inlet keeps 60% of its total pressure.

## Quick start

Needs Python 3.12 or newer.

```bash
git clone https://github.com/JuanPabloRoldan/HyPyRider.git
cd HyPyRider
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[plot]"
```

```python
import numpy as np
from hypyrider.aerodynamics import FlightCondition
from hypyrider.heating import heating
from hypyrider.optimizer import optimize_waverider

condition = FlightCondition.at_altitude(8, 30000)      # Mach 8 at 30 km
best = optimize_waverider(condition, cone_angle=np.radians(7), length=10, edge_radius=0.01,
                          limits={"volumetric_efficiency": (0.15, None), "span_to_length": (None, 0.8)})

best.performance["L_D"]                                # 5.51
best.surface.write_stl("waverider.stl", both_sides=True)   # lower surface and leading edge
heating(best.surface, condition)                       # a table, one row per surface cell
```

More to run, in [examples/](examples):

| Script | What it does | Time |
| --- | --- | --- |
| `design_point.py` | One shape and its pressures | Seconds |
| `optimize.py` | The best shape. Add `outputs expansion` to shape the top too | 10 seconds, or 2 minutes |
| `export_heating.py` | Heating along a flight, for a heat-shield code | 30 seconds |
| `readme_images.py` | Every picture on this page | 1 to 2 minutes |

## How accurate it is

<img src="docs/images/accuracy.png" alt="Lift and drag against NASA CFD, and the range of differences from published measurements" width="100%">

The sources are NASA and NACA reports, listed in [limits.md](docs/limits.md) with everything the method leaves out. The main gap: no force data was found above Mach 6 for a waverider with a published shape. There, HyPyRider is only checked against design codes that use the same theory.

## Develop

```bash
pip install -r requirements-dev.txt   # the pinned versions CI uses
pytest
ruff check .
```

Both checks run in CI on every pull request. Every new solver needs a test against an exact or independent solution, and reference numbers must come from a document you have opened. If a change moves the results, redraw the pictures with `python examples/readme_images.py`.

```text
src/hypyrider/   the package
examples/        scripts that use it
docs/            guide, limits and pictures
data/            input geometry
interface/       file format shared with the heat-shield code, and its validator
tests/           one test file per module
```

## License

[MIT](LICENSE)
