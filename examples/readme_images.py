"""Draws the images in the README. HyPyRider computes every shape and number in them, except that the
measured values and accuracy ranges in accuracy.png are copied from tests/ and docs/.

    python examples/readme_images.py [output folder] [image ...]

Without image names it draws them all, in about a minute. Needs `pip install -e ".[plot]"` and, on a
machine without a screen, the libosmesa6 package.
"""
import sys
from functools import cache
from pathlib import Path
from unittest import mock

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize

from hypyrider import optimizer
from hypyrider.aerodynamics import FlightCondition, analyze, upper_edge_conditions, upper_grid, viscosity
from hypyrider.aerotherm_export import heating_history
from hypyrider.atmosphere import R_AIR
from hypyrider.blunt_leading_edge import blunt_leading_edge
from hypyrider.busemann_inlet import design_busemann_inlet
from hypyrider.conical_flow_analyzer import ConicalFlowAnalyzer
from hypyrider.heating import heating
from hypyrider.off_design_flow import OffDesignFlow
from hypyrider.optimizer import leading_edge_from_shape, optimize_waverider
from hypyrider.trajectory import entry_trajectory
from hypyrider.waverider_geometry import build_lower_surface

M, ALTITUDE, CONE, LENGTH, EDGE_RADIUS = 8.0, 30000, np.radians(7), 10.0, 0.010
CONDITION = FlightCondition.at_altitude(M, ALTITUDE)  # turbulent, 1000 K wall
LIMITS = {"volumetric_efficiency": (0.15, None), "span_to_length": (None, 0.8)}

BACK, INK, MUTED, GRID = "#0d1117", "#efefef", "#9c9c9c", "#303030"
BLUE, ORANGE, AQUA = "#338ced", "#e76624", "#00a888"
HEAT = LinearSegmentedColormap.from_list("heat", matplotlib.colormaps["inferno"](np.linspace(0.22, 0.97, 256)))
BLUES = LinearSegmentedColormap.from_list("blues", ["#0e3d7e", "#1757ac", "#257de0", "#6aabf1", "#cce3fd"])

plt.rcParams.update({
    "figure.facecolor": BACK, "axes.facecolor": BACK, "savefig.facecolor": BACK, "text.color": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 11, "axes.titlesize": 12.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12, "lines.linewidth": 2,
    "legend.frameon": False})


# The vehicle in every picture

@cache
def optimized():
    """The best vehicle, and every shape the optimizer tried on the way that kept to the limits."""
    tried = []

    def record(surface, condition):
        result = analyze(surface, condition)
        tried.append((surface, result))
        return result

    with mock.patch.object(optimizer, "analyze", record):
        best = optimize_waverider(CONDITION, CONE, LENGTH, limits=LIMITS, edge_radius=EDGE_RADIUS,
                                  starts=[(0.3, 0.7, 0.0, 0.0, 0.0)])
    return best, tried


@cache
def vehicle(sharp=False):
    """The best shape on a finer grid."""
    theta_s = ConicalFlowAnalyzer(M, 1.4).shock_angle(CONE)
    leading_edge, _ = leading_edge_from_shape(optimized()[0].shape, theta_s, LENGTH, n_points=81)
    surface = build_lower_surface(M, 1.4, theta_s, leading_edge, n_steps=60)
    return surface if sharp else blunt_leading_edge(surface, EDGE_RADIUS)


def flux(table, T_wall=CONDITION.T_wall):
    """Heat flux into a wall at one temperature, MW/m^2."""
    return table["CH0_kg_m2_s"] * (table["h_r_J_kg"] - 3.5 * R_AIR * (T_wall - 298.15)) / 1e6


# 3D pictures

def add_heat(plotter, parts, **shading):
    for part in parts:
        plotter.add_mesh(part, scalars="value", cmap=HEAT, clim=(HEAT_NORM.vmin, HEAT_NORM.vmax), log_scale=True,
                         show_scalar_bar=False, smooth_shading=True, **shading)


def sheet(grid, values=None):
    """Both halves of an (n, m, 3) grid, with (n - 1, m - 1) cell values smoothed onto the points."""
    halves = []
    for sign in (1, -1):
        half = pv.StructuredGrid(*(grid * [1, 1, sign])[:, :, None].transpose(3, 0, 1, 2))
        if values is not None:
            half.cell_data["value"] = values.ravel(order="F")
            half = half.cell_data_to_point_data()
        halves.append(half)
    return halves


def base_face(surface):
    """The flat back of the vehicle."""
    return sheet(np.stack([surface.grid[:, -1], upper_grid(surface)[:, -1]], axis=1))


def cone(theta, x, start=0.0, sweep=(0, 2 * np.pi)):
    """Cone around the x axis; an azimuth of 0 points down."""
    x, azimuth = np.meshgrid([start, x], np.linspace(*sweep, 181), indexing="ij")
    r = x * np.tan(theta)
    return pv.StructuredGrid(*(a[:, :, None] for a in (x, -r * np.cos(azimuth), r * np.sin(azimuth))))


def scene(size):
    plotter = pv.Plotter(off_screen=True, window_size=size, lighting="none")
    plotter.set_background(BACK)
    plotter.enable_anti_aliasing("ssaa")
    plotter.add_light(pv.Light(light_type="headlight", intensity=0.75))
    plotter.add_light(pv.Light(position=(-5, 20, 15), focal_point=(5, 0, 0), intensity=0.45))
    return plotter


def shoot(plotter, position, focus, zoom=1.0, up=(0, 1, 0)):
    plotter.camera_position = [position, focus, up]
    plotter.camera.zoom(zoom)
    picture = plotter.screenshot(return_img=True)
    plotter.close()
    return picture


def heated(surface, condition=CONDITION):
    """Grids of the vehicle with its heat flux."""
    table = heating(surface, condition).assign(q=lambda t: flux(t))
    parts = []
    for region, grid in (("lower", surface.grid), ("upper", upper_grid(surface)), ("leading_edge", surface.edge)):
        values = np.full((grid.shape[0] - 1, grid.shape[1] - 1), np.nan)
        rows = table[table["region"] == region]
        values[rows["strip"], rows["cell"]] = rows["q"]
        parts += sheet(grid, values)
    return parts, table


def picture_axes(figure, box, picture):
    axes = figure.add_axes(box)
    axes.imshow(picture)
    axes.axis("off")
    return axes


def colour_bar(figure, box, cmap, norm, label, ticks):
    bar = figure.colorbar(matplotlib.cm.ScalarMappable(norm, cmap), cax=figure.add_axes(box),
                          orientation="horizontal", ticks=ticks)
    bar.outline.set_visible(False)
    bar.ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    bar.ax.set_xticklabels([f"{t:g}" for t in ticks])
    bar.ax.tick_params(length=0)
    bar.ax.set_title(label, fontsize=10, fontweight="normal", color=MUTED, pad=6)


HEAT_NORM, HEAT_TICKS = LogNorm(0.01, 2), [0.01, 0.03, 0.1, 0.3, 1]


def hero(out):
    surface = vehicle()
    parts, _ = heated(surface)
    theta_s, base = surface.flow_table["Theta (radians)"].iloc[-1], surface.grid[0, -1, 0]
    nose = surface.grid[0, 0]
    plotter = scene((3200, 1520))
    add_heat(plotter, parts, ambient=0.55, diffuse=0.6, specular=0.1)
    for part in base_face(surface):
        plotter.add_mesh(part, color="#474747", ambient=0.5)
    shock = cone(theta_s, base, start=nose[0] * 0.35)
    plotter.add_mesh(shock, color="#6aabf1", opacity=0.16, smooth_shading=True)
    rim = shock.points[np.isclose(shock.points[:, 0], base)]
    plotter.add_mesh(pv.lines_from_points(rim), color="#6aabf1", line_width=3, opacity=0.6)
    picture = shoot(plotter, (nose[0] - 9, -8.5, 13), (base - 5.6, -0.95, 0), 1.6)

    result = analyze(surface, CONDITION)
    figure = plt.figure(figsize=(16, 7.6))
    picture_axes(figure, (0, 0, 1, 1), picture)
    figure.text(0.03, 0.875, "HyPyRider", fontsize=40, fontweight="bold")
    figure.text(0.03, 0.815, "Hypersonic waverider design in plain Python", fontsize=18, color=MUTED)
    for i, (value, name) in enumerate((
            (f"{result['L_D']:.1f}", "lift-to-drag ratio"), (f"{result['length']:.1f} m", "length"),
            (f"{result['span']:.1f} m", "span"), (f"{result['volume']:.1f} m³", "volume"))):
        figure.text(0.03 + 0.105 * i, 0.105, value, fontsize=24, fontweight="bold")
        figure.text(0.03 + 0.105 * i, 0.06, name, fontsize=13, color=MUTED)
    colour_bar(figure, (0.71, 0.895, 0.26, 0.022), HEAT, HEAT_NORM,
               "Heat flux into a 1000 K wall, MW/m². Mach 8 at 30 km", HEAT_TICKS)
    figure.savefig(out / "hero.png", dpi=125)


def how_it_works(out):
    surface = vehicle(sharp=True)
    theta_s, base = surface.flow_table["Theta (radians)"].iloc[-1], surface.grid[0, -1, 0]
    edge = surface.grid[:, 0]
    edge = np.concatenate([edge[::-1] * [1, 1, -1], edge[1:]])
    pictures = []
    for step in range(3):
        plotter = scene((1400, 1080))
        start = surface.grid[0, 0, 0] * 0.3
        shock = cone(theta_s, base, start)
        plotter.add_mesh(shock, color="#6aabf1", opacity=0.22 if step < 2 else 0.12, smooth_shading=True)
        rim = shock.points[np.isclose(shock.points[:, 0], base)]
        plotter.add_mesh(pv.lines_from_points(rim), color="#6aabf1", line_width=4)
        if step < 2:
            plotter.add_mesh(cone(CONE, base, start), color="#9aa4b0", smooth_shading=True)
        if step:
            plotter.add_mesh(pv.lines_from_points(edge), color=ORANGE, line_width=9)
        if step == 1:
            for line in surface.grid[:-1:6]:
                for sign in (1, -1):
                    plotter.add_mesh(pv.lines_from_points(line * [1, 1, sign]), color="#cce3fd", line_width=4)
        if step == 2:
            for part in sheet(surface.grid) + sheet(upper_grid(surface)):
                plotter.add_mesh(part, color="#dfe5ec", smooth_shading=True, ambient=0.25)
            for part in base_face(surface):
                plotter.add_mesh(part, color="#474747", ambient=0.5)
        pictures.append(shoot(plotter, (-8, -11, 15), (base * 0.66, -0.2, 0), 1.45))

    figure = plt.figure(figsize=(16, 5.6))
    titles = (("1  Solve the flow",
               "A cone at Mach 8 makes a conical shock (blue).\nThe flow between them has an exact solution."),
              ("2  Trace the streamlines",
               "Draw a leading edge on the shock (orange) and\nfollow the flow from it to get the lower surface."),
              ("3  Keep the shape",
               "The shock stays attached to the edge, so the\nhigh pressure stays under the vehicle."))
    for i, (picture, (title, text)) in enumerate(zip(pictures, titles)):
        picture_axes(figure, (0.005 + i / 3, 0.0, 0.323, 0.72), picture)
        figure.text(0.02 + i / 3, 0.95, title, fontsize=18, fontweight="bold", va="top")
        figure.text(0.02 + i / 3, 0.86, text, fontsize=13.5, color=MUTED, linespacing=1.4, va="top")
    figure.savefig(out / "how_it_works.png", dpi=125)


def optimizer_run(out):
    _, tried = optimized()
    kept = []  # each new best shape within the limits
    for i, (surface, result) in enumerate(tried):
        within = (result["volumetric_efficiency"] >= 0.15 * 0.999 and result["span"] / result["length"] <= 0.8 * 1.001)
        if within and (not kept or result["L_D"] > kept[-1][2]["L_D"]):
            kept.append((i + 1, surface, result))
    kept.append((len(tried), *kept[-1][1:]))
    counts, values = [k[0] for k in kept], [k[2]["L_D"] for k in kept]
    print(f"  {len(tried)} shapes tried, L/D {values[0]:.2f} to {values[-1]:.2f}, {len(kept)} improvements")

    figure = plt.figure(figsize=(9, 4))
    view, curve = figure.add_axes((0.0, 0.0, 0.58, 0.88)), figure.add_axes((0.66, 0.18, 0.31, 0.58))
    figure.text(0.03, 0.91, "The optimizer reshapes the leading edge", fontsize=14, fontweight="bold")

    def draw(index):
        count, surface, result = kept[index]
        plotter = scene((1044, 704))
        base = surface.grid[0, -1, 0]
        for part in sheet(surface.grid) + sheet(upper_grid(surface)) + sheet(surface.edge):
            part.translate((-base, 0, 0), inplace=True)
            plotter.add_mesh(part, color="#6aabf1", smooth_shading=True, ambient=0.25)
        for part in base_face(surface):
            part.translate((-base, 0, 0), inplace=True)
            plotter.add_mesh(part, color="#474747", ambient=0.5)
        view.clear()
        view.imshow(shoot(plotter, (-15, -13, 11), (-4.6, -1.5, 0), 1.4))
        view.axis("off")
        curve.clear()
        curve.step(counts, values, where="post", color="#474747")
        curve.step(counts[:index + 1], values[:index + 1], where="post", color=BLUE)
        curve.plot(count, result["L_D"], "o", color=BLUE, markersize=9, markeredgecolor=BACK, markeredgewidth=2,
                   clip_on=False)
        curve.set(xlabel="Shapes tried", xlim=(0, len(tried)))
        curve.set_title(f"Best L/D so far: {result['L_D']:.2f}")

    # Pillow merges equal frames, so the last one is held by repeating it
    FuncAnimation(figure, draw, frames=[*range(len(kept)), *[len(kept) - 1] * 12]).save(
        out / "optimizer.gif", PillowWriter(fps=6), dpi=100)


def off_design(out):
    surface = vehicle()
    flow = OffDesignFlow(M, 1.4, surface.flow_table["Theta (radians)"].iloc[-1])
    alphas = np.linspace(-2, 8, 41)
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.9), gridspec_kw={"wspace": 0.2})
    for M_flight, colour in ((6, AQUA), (8, BLUE), (10, ORANGE)):
        condition = FlightCondition.at_altitude(M_flight, ALTITUDE)
        results = [analyze(surface, condition, flow, a) for a in alphas]
        for ax, name in zip(axes, ("CL", "CD", "L_D")):
            ax.plot(alphas, [r[name] for r in results], color=colour, label=f"Mach {M_flight}")
    for ax, title in zip(axes, ("Lift coefficient", "Drag coefficient", "Lift-to-drag ratio")):
        ax.set_title(title)
        ax.set_xlabel("Angle of attack, degrees")
    axes[0].legend(labelcolor=INK)
    figure.savefig(out / "off_design.png", dpi=125, bbox_inches="tight", pad_inches=0.25)


def heating_picture(out):
    surface = vehicle()
    parts, table = heated(surface)
    base = surface.grid[0, -1, 0]
    figure = plt.figure(figsize=(16, 5.8))
    for title, side, bottom in (("Upper surface", 1, 0.55), ("Lower surface", -1, 0.17)):
        plotter = scene((1400, 560))
        plotter.enable_parallel_projection()
        add_heat(plotter, parts, lighting=False)
        plotter.camera_position = [(base - 5, side * 30, 0), (base - 5, 0, 0), (0, 0, -side)]
        plotter.camera.parallel_scale = 2.1
        picture_axes(figure, (0.02, bottom, 0.46, 0.36), plotter.screenshot(return_img=True))
        plotter.close()
        figure.text(0.02, bottom + 0.35, title, fontsize=12.5, fontweight="bold")
    colour_bar(figure, (0.09, 0.075, 0.31, 0.022), HEAT, HEAT_NORM,
               "Heat flux into a 1000 K wall at Mach 8 and 30 km, MW/m²", HEAT_TICKS)

    glide = entry_trajectory(n_points=61, V0=2750, flight_path_deg=-0.15, altitude0=41000,
                             ballistic_coefficient=6000, lift_to_drag=4.0, t_end=600)
    lower = table[(table["region"] == "lower") & (table["strip"] == 0)]
    edge = table[(table["region"] == "leading_edge") & (table["strip"] == len(surface.grid) // 3)]
    rows = [table.index[table["region"] == "nose"][0], edge["s_m"].abs().idxmin(), (lower["s_m"] - 5).abs().idxmin()]
    _, history = heating_history(surface, M, glide, rows)
    ax = figure.add_axes((0.56, 0.14, 0.41, 0.72))
    for (_, part), name, colour in zip(history.groupby("station_id", sort=False),
                                       ("Nose", "Leading edge", "Lower surface, 5 m back"), (ORANGE, BLUE, AQUA)):
        ax.plot(part["t_s"] / 60, flux(part), color=colour)
        ax.annotate(name, (part["t_s"].iloc[12] / 60, flux(part).iloc[12]), (0, 8), textcoords="offset points")
    ax.set(yscale="log", xlabel="Time, minutes", xlim=(0, 10))
    ax.yaxis.set_major_formatter("{x:g}")
    ax.set_title("Along an example glide from Mach 8.7 at 41 km, MW/m²")
    figure.savefig(out / "heating.png", dpi=125)


def expansion(out):
    """Two optimized vehicles of the same volumetric efficiency; the grids are coarse to save time."""
    options = {"limits": LIMITS, "starts": optimizer.STARTS[1:2], "n_points": 17, "n_steps": 12, "max_iterations": 200}
    figure = plt.figure(figsize=(16, 5.2))
    norm = Normalize(0.4, 1)
    for i, title in enumerate(("Straight along the flow", "Shaped by an expansion")):
        best = optimize_waverider(CONDITION, CONE, LENGTH, expansion=bool(i), **options)
        surface = best.surface
        pressure = np.broadcast_to(upper_edge_conditions(surface, CONDITION)[0] / CONDITION.p,
                                   [n - 1 for n in upper_grid(surface).shape[:2]])
        print(f"  L/D {best.performance['L_D']:.3f}, lowest pressure ratio {pressure.min():.3f}")
        plotter = scene((1500, 800))
        base = surface.grid[0, -1, 0]
        for part in sheet(upper_grid(surface), pressure):
            plotter.add_mesh(part, scalars="value", cmap=BLUES, clim=(norm.vmin, norm.vmax), show_scalar_bar=False,
                             smooth_shading=True, ambient=0.6, diffuse=0.45)
        for part in base_face(surface):
            plotter.add_mesh(part, color="#474747", ambient=0.5)
        picture_axes(figure, (0.0 + i / 2, 0.12, 0.5, 0.72),
                     shoot(plotter, (base + 9, 8, 10), (base - 4.2, surface.grid[0, -1, 1] + 0.1, 0), 1.5))
        figure.text(0.03 + i / 2, 0.9, title, fontsize=15, fontweight="bold")
        figure.text(0.03 + i / 2, 0.835, f"L/D {best.performance['L_D']:.1f}", fontsize=14, color=MUTED)
    colour_bar(figure, (0.36, 0.09, 0.28, 0.025), BLUES, norm, "Pressure on top, over freestream",
               [0.4, 0.6, 0.8, 1])
    figure.savefig(out / "expansion.png", dpi=125)


def inlet(out):
    design = design_busemann_inlet(M1=7, M_exit=3)
    table, contour = design.flow_table, design.contour
    theta, mach = table["Theta (radians)"].values, table["Mach"].values
    x_end = contour[0, 0]
    x = np.linspace(contour[-1, 0] * 1.06, x_end + 2.5, 1500)
    r = np.linspace(0, contour[-1, 1], 420)
    X, R = np.meshgrid(x, r)
    angle = np.arctan2(R, X)
    order = np.argsort(theta)
    field = np.interp(angle, theta[order], mach[order])
    field = np.where(angle < design.shock_angle, design.M_exit, field)
    wall = np.where(x < x_end, np.interp(x, contour[::-1, 0], contour[::-1, 1]), contour[0, 1])
    field = np.where((R > wall) & (x > contour[-1, 0]), np.nan, field)
    figure, ax = plt.subplots(figsize=(18, 5.6))
    norm = Normalize(3, 7)
    for sign in (1, -1):
        ax.pcolormesh(X, sign * R, field, cmap=BLUES, norm=norm, shading="nearest", rasterized=True)
        inside = x > contour[-1, 0]
        ax.plot(x[inside], sign * wall[inside], color=INK, linewidth=3)
        ax.plot([0, x_end], [0, sign * contour[0, 1]], color=ORANGE, linewidth=2)
    ax.annotate("Shock", (x_end / 2, 0.55), (-14, 12), textcoords="offset points", ha="right", color=BACK,
                fontweight="bold", arrowprops={"arrowstyle": "-", "color": BACK})
    ax.set_aspect("equal")
    ax.axis("off")
    bar = figure.colorbar(matplotlib.cm.ScalarMappable(norm, BLUES), ax=ax, shrink=0.75, pad=0.015, ticks=range(3, 8))
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    bar.ax.set_title("Mach", fontsize=11, fontweight="normal", color=MUTED, pad=10)
    ax.set_title(f"Mach 7 to 3, keeping {design.total_pressure_recovery:.1%} of the total pressure without friction")
    figure.savefig(out / "inlet.png", dpi=125, bbox_inches="tight", pad_inches=0.25)


def accuracy(out):
    """The data and setup of tests/test_off_design_aerodynamics.py, and the ranges in docs/."""
    T = 610 / 1.8 / (1 + 0.2 * 4**2)
    rho = 2e6 / 0.3048 * viscosity(T) / (4 * np.sqrt(1.4 * R_AIR * T))
    condition = FlightCondition(4.0, rho * R_AIR * T, T, T_wall=585 / 1.8)
    surface = optimize_waverider(
        condition, np.radians(8.1), 0.6096, starts=[(0.5, 0.7, 0.03, 0.04, 0.03)], n_points=17, n_steps=12,
        max_iterations=200, limits={"nose": (0.4995, 0.5005), "volumetric_efficiency": (0.112, None),
                                    "span_to_length": (None, 0.824)}).surface
    flow = OffDesignFlow(4.0, 1.4, surface.flow_table["Theta (radians)"].iloc[-1])
    cfd = np.array([(-4, -0.036, 0.0075), (0, 0.040, 0.0074), (2, 0.079, 0.0120), (4, 0.117, 0.0194),
                    (8, 0.197, 0.0443)]).T
    alphas = np.linspace(-4, 8, 49)
    ours = [analyze(surface, condition, flow, a) for a in alphas]

    figure = plt.figure(figsize=(16, 5.6))
    for i, (name, title) in enumerate((("CL", "Lift coefficient"), ("CD", "Drag coefficient"))):
        ax = figure.add_axes((0.045 + 0.225 * i, 0.14, 0.18, 0.66))
        ax.plot(alphas, [r[name] for r in ours], color=BLUE, label="HyPyRider")
        ax.plot(cfd[0], cfd[i + 1], "o", color=ORANGE, markersize=9, markeredgecolor=BACK, markeredgewidth=2,
                label="NASA CFD")
        ax.set_title(title)
        ax.set(xlabel="Angle of attack, degrees", xticks=range(-4, 9, 4))
        if not i:
            ax.legend(labelcolor=INK, loc="upper left")
    figure.text(0.045, 0.925, "Mach 4 waverider against Navier-Stokes solutions", fontsize=15, fontweight="bold")

    ranges = (("Lift, Mach 4 waverider, CFD", -8, 8), ("Drag, Mach 4 waverider, CFD", -3, 3),
              ("Lift, Mach 6 waverider, tunnel", -12, 12), ("Drag, Mach 6 waverider, tunnel", -13, 13),
              ("Lift, Mach 4 design at Mach 2.3, tunnel", 10, 18),
              ("Laminar heating, cones, tunnel", -6, 13), ("Same at 5 to 20° incidence, tunnel", -7, 9),
              ("Same at low density, tunnel", 10, 40),
              ("Laminar heating, Mach 20, flight", -25, -9), ("Turbulent heating, Mach 20, flight", -13, 0),
              ("Laminar edge stagnation line, tunnel", -11, 17), ("Turbulent edge stagnation line, tunnel", 0, 18))
    ax = figure.add_axes((0.735, 0.14, 0.25, 0.7))
    ax.axvline(0, color=MUTED, linewidth=1.5)
    for y, (_, low, high) in enumerate(ranges):
        ax.plot([low, high], [y, y], color=BLUE, linewidth=8, solid_capstyle="butt")
    ax.set_yticks(range(len(ranges)), [name for name, *_ in ranges], color=INK)
    ax.set_xticks(range(-20, 41, 20), ["-20%", "0", "+20%", "+40%"])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=0)
    ax.spines[["left", "bottom"]].set_visible(False)
    figure.text(0.53, 0.925, "HyPyRider compared with measurements and CFD", fontsize=15, fontweight="bold")
    figure.savefig(out / "accuracy.png", dpi=125)


IMAGES = {"hero": hero, "how_it_works": how_it_works, "optimizer": optimizer_run, "off_design": off_design,
          "heating": heating_picture, "expansion": expansion, "inlet": inlet, "accuracy": accuracy}

if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/images")
    folder.mkdir(parents=True, exist_ok=True)
    for image in sys.argv[2:] or IMAGES:
        print(image)
        IMAGES[image](folder)
