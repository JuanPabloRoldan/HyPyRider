# Manual

One page for each thing HyPyRider can do: a picture, how to use it, what to watch for, and its modules with what each was checked against. The [front page](../../README.md) is the short version. [limits.md](../limits.md) has the accuracy figures and everything the method leaves out, and [todo.md](../todo.md) lists known problems and next steps.

| Page | What it covers |
| --- | --- |
| [Shape](shape.md) | Build a waverider from a leading edge, round the edge, save it as STL |
| [Optimize](optimize.md) | Find the best shape within limits, at one condition or over a whole flight |
| [Forces](forces.md) | Lift, drag and trim at any Mach number and angle, and pressure leaking around the edge |
| [Stability](stability.md) | Where the center of gravity must sit, and whether the vehicle is stable |
| [Flaps](flaps.md) | Balance the vehicle with a flap, and optimize shapes as they fly |
| [Upper surface](upper-surface.md) | Shape the top with an expansion for a better lift-to-drag ratio |
| [Heating](heating.md) | Heating of the surfaces, edge and nose, along a flight, and files for a heat-shield code |
| [Inlet](inlet.md) | Busemann inlets, with friction and starting limits |

Coordinates: x points downstream along the cone axis from the cone vertex, and the lower surface faces -y. Angles are in radians unless a name ends in `_deg`.

## Shared building blocks

| What it does | Module | Checked against |
| --- | --- | --- |
| Oblique shocks, isentropic relations | `oblique_shock_solver`, `isentropic_relations_solver` | Reference values |
| Velocity interpolation on a body-fitted grid | `metric_derivative_solver` | Its two methods agree |

## Adding a capability

Give each new capability a place in the same pull request as its code:

1. **Manual.** A new subject gets its own page here, laid out like the others, and a row in the table above. A variation of an existing one, such as another way to make shapes, gets a section on that page.
2. **Modules.** Every new module gets a row in the module table of its page.
3. **Picture.** Add a function to `examples/docs_images.py` that draws it from HyPyRider's own results.
4. **Front page.** Only a new page adds to it: one tile, with a picture without text and one sentence. Numbers and details stay in the manual.
5. **Limits.** Accuracy and what is left out go in [limits.md](../limits.md). What you leave for later goes in [todo.md](../todo.md).

`tests/test_docs.py` fails if a module, page, tile or picture is missing, or a link is broken.
