<p align="center">
  <img src="docs/images/hero.png" alt="An optimized waverider under its conical shock, coloured by heat flux" width="100%">
</p>

<p align="center">
  <a href="https://github.com/JuanPabloRoldan/HyPyRider/actions/workflows/tests.yml"><img src="https://github.com/JuanPabloRoldan/HyPyRider/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-257de0" alt="Python 3.12 or newer">
</p>

HyPyRider (**Hy**personic **Py**thon wave**Rider**) designs vehicles that ride their own shock wave. Give it a Mach number, an altitude and your limits. In seconds it finds the shape with the best lift-to-drag ratio, then works out its lift, drag, balance and heating.

It is a fast tool for finding and comparing shapes, not a replacement for full CFD. It is all Python, built on NumPy, SciPy and pandas, and needs no commercial software. HyPyRider computed the vehicles, flows and curves in every picture here.

**[How it works](#how-it-works) · [What it can do](#what-it-can-do) · [Quick start](#quick-start) · [Accuracy](#how-accurate-it-is) · [Manual](docs/manual/README.md)**

## How it works

A waverider keeps the high pressure behind its shock wave under its body, where it makes lift. HyPyRider starts from a flow it can solve exactly and cuts the vehicle out of it, so the shape and its pressures come together, without a CFD run.

<img src="docs/images/how_it_works.png" alt="Three steps: solve the flow around a cone, trace streamlines from a leading edge, keep the shape" width="100%">

That takes milliseconds, so the optimizer can try hundreds of shapes. The same flow then feeds everything else:

```mermaid
flowchart LR
    A["Mach, altitude,<br>your limits"] --> B["Shape"]
    B --> C["Lift, drag,<br>balance"]
    C -- "optimizer" --> B
    C --> D["Other speeds<br>and angles"]
    C --> E["Heating<br>along a flight"]
    B --> G["STL for CAD<br>and meshing"]
    E --> F["Files for a<br>heat-shield code"]
```

## What it can do

Each picture leads to its page in the [manual](docs/manual/README.md), with how to use it, its modules and what they were checked against.

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/manual/shape.md"><img src="docs/images/tile_shape.png" alt="Shape" width="100%"></a>
      <br><b><a href="docs/manual/shape.md">Shape</a></b><br>Cut a vehicle out of the flow behind a round shock or one you draw, with a sharp or rounded edge.
    </td>
    <td width="50%" valign="top">
      <a href="docs/manual/optimize.md"><img src="docs/images/tile_optimize.png" alt="Optimize" width="100%"></a>
      <br><b><a href="docs/manual/optimize.md">Optimize</a></b><br>Search for the best shape within your limits.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/manual/forces.md"><img src="docs/images/tile_forces.png" alt="Forces" width="100%"></a>
      <br><b><a href="docs/manual/forces.md">Forces</a></b><br>Get lift and drag at any Mach number and angle, and see pressure escape around the edge.
    </td>
    <td width="50%" valign="top">
      <a href="docs/manual/stability.md"><img src="docs/images/tile_stability.png" alt="Stability" width="100%"></a>
      <br><b><a href="docs/manual/stability.md">Stability</a></b><br>Find where the center of gravity must sit.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/manual/flaps.md"><img src="docs/images/tile_flaps.png" alt="Flaps" width="100%"></a>
      <br><b><a href="docs/manual/flaps.md">Flaps</a></b><br>Balance the vehicle with a flap, and see what it costs.
    </td>
    <td width="50%" valign="top">
      <a href="docs/manual/upper-surface.md"><img src="docs/images/tile_upper_surface.png" alt="Upper surface" width="100%"></a>
      <br><b><a href="docs/manual/upper-surface.md">Upper surface</a></b><br>Shape the top for a better lift-to-drag ratio.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/manual/heating.md"><img src="docs/images/tile_heating.png" alt="Heating" width="100%"></a>
      <br><b><a href="docs/manual/heating.md">Heating</a></b><br>Map the heat along a flight, ready for a heat-shield code.
    </td>
    <td width="50%" valign="top">
      <a href="docs/manual/inlet.md"><img src="docs/images/tile_inlet.png" alt="Inlet" width="100%"></a>
      <br><b><a href="docs/manual/inlet.md">Inlet</a></b><br>Design a round inlet that slows the air for an engine.
    </td>
  </tr>
</table>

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
| `docs_images.py` | Every picture here and in the manual | About 3 minutes |

## How accurate it is

<img src="docs/images/accuracy.png" alt="Lift and drag against NASA CFD, and the range of differences from published measurements" width="100%">

The sources are NASA and NACA reports, listed in [limits.md](docs/limits.md) with everything the method leaves out. The main gap: no force data was found above Mach 6 for a waverider with a published shape. There, HyPyRider is only checked against design codes that use the same theory. Known problems and next steps are in [todo.md](docs/todo.md).

## Develop

```bash
pip install -r requirements-dev.txt   # the pinned versions CI uses
pytest
ruff check .
```

Both checks run in CI on every pull request. Every new solver needs a test against an exact or independent solution, and reference numbers must come from a document you have opened. If a change moves the results, redraw the pictures with `python examples/docs_images.py`.

A new capability also needs a place in the manual: see [Adding a capability](docs/manual/README.md#adding-a-capability).

```text
src/hypyrider/   the package
examples/        scripts that use it
docs/            manual, limits and pictures
data/            input geometry
interface/       file format shared with the heat-shield code, and its validator
tests/           one test file per module
```

## License

[MIT](LICENSE)
