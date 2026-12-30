"""
Writes the heating of a waverider as an aerotherm folder, for a heat-shield code.

    export_case("case", surface, M_design=8, trajectory=trajectory)

The format is described in interface/README.md, and interface/aerotherm.py
checks a folder. A folder holds case.json, stations.csv, trajectory.csv and
heating.csv. The film coefficient has no blowing, radiation or hot-wall
correction in it.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from hypyrider.aerodynamics import FlightCondition
from hypyrider.atmosphere import R_AIR
from hypyrider.heating import ATTACHMENT_LINE_LIMIT, heating
from hypyrider.off_design_flow import OffDesignFlow
from hypyrider.trajectory import trajectory_from_table

SCHEMA_VERSION = "0.1"
STATION_COLUMNS = ["station_id", "region", "x_m", "y_m", "z_m", "nx", "ny", "nz", "s_m", "R_nose_m"]
HEATING_COLUMNS = ["t_s", "station_id", "CH0_kg_m2_s", "h_r_J_kg", "p_w_Pa", "q_rad_W_m2", "bl_state"]
HEATING_METHOD = (
    "Surfaces: reference-temperature flat-plate laws with Reynolds analogy, and streamline spreading on the lower "
    "surface. Leading edge: swept cylinder, Fay-Riddell with a sweep correction (laminar) or flat-plate law on a "
    "spreading streamline (turbulent). Nose: Fay-Riddell sphere.")
# Every case carries these. Percentages are ours against measurements; see tests/test_heating.py for the sources.
LIMITS = (
    "VALIDATED at zero incidence. Laminar surfaces: -6 to +13% in a Mach 10.6 tunnel, but 9 to 25% low in Mach 20 "
    "flight; one low-density tunnel set is 16 to 40% below us, which its report cannot explain either. Turbulent "
    "surfaces: 0 to 13% low in flight, for an assumed wall temperature. Edge stagnation line: -11 to +18%. Sides of "
    "the edge, to 60 deg from that line: 20% low to 13% high laminar, up to 23% high turbulent.",
    "UPPER LIMIT. The station 'nose' is a sphere of the local edge radius; a flatter nose gets as little as 0.7 of it.",
    "ESTIMATED. Flow and heating away from the design Mach number or at incidence, least reliable near the swept outer "
    "edge. On the windward side of a 15 deg cone at Mach 10.6 and up to 20 deg incidence, laminar heating is "
    "within 9%.",
    "ASSUMED. Perfect gas; no heating bump at transition; no effect of edge bluntness further back; "
    "shock-layer radiation neglected (q_rad = 0), not calculated; continuum flow at every altitude.",
    "1-D conduction may not hold at the leading edge, where the radius can be close to the heat-shield thickness.",
)

EXPANSION_LIMIT = (
    "ESTIMATED. This vehicle has an expansion upper surface. Away from the design point its flow keeps the expansion "
    "angle of the design point, which puts the suction 3% low to 11% high between Mach 4 and 12. Thick boundary "
    "layers weaken the expansion, so pressure and heating there can be higher than given.")


def _commit():
    """Commit of this code, marked if it has local changes, or "unknown" outside a repository."""
    def git(*args):
        return subprocess.run(["git", "-C", str(Path(__file__).parent), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    try:
        return git("rev-parse", "HEAD") + ("-modified" if git("status", "--porcelain", "-uno") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def select_stations(table, n_strips=4, n_cells=4):
    """
    Evenly spaced rows of a heating() table, with every strip chosen from the
    centreline to the wingtip. On the leading edge the stagnation line is
    always included, and so is the nose.

    Returns
    -------
    np.ndarray
        Row labels.
    """
    def spread(values, n):
        return values[np.unique(np.linspace(0, len(values) - 1, n).round().astype(int))]

    chosen = []
    for region, rows in table.groupby("region", sort=False):
        for strip in spread(rows["strip"].unique(), n_strips):
            line = rows[rows["strip"] == strip]
            chosen += list(spread(line.index.values, n_cells))
            if region == "leading_edge":
                chosen.append(line["s_m"].idxmin())
    return np.unique(chosen)


def design_point_trajectory(M, altitude, duration):
    """Constant flight at a Mach number and altitude (m) for a duration (s)."""
    speed = M * np.sqrt(1.4 * R_AIR * FlightCondition.at_altitude(M, altitude).T)
    return trajectory_from_table([0, duration], [altitude] * 2, [speed] * 2)


def heating_history(surface, M_design, trajectory, rows=None, T_wall=1000.0, transition_reynolds=0.0,
                    attachment_line_limit=ATTACHMENT_LINE_LIMIT):
    """
    Heating along a trajectory.

    Parameters
    ----------
    surface : LowerSurface
        In metres.
    M_design : float
        Mach number the surface was built for, with a specific heat ratio of 1.4.
    trajectory : pd.DataFrame
        From hypyrider.trajectory. The flight must be fast enough for an
        attached shock, about Mach 3 or more for a slender shape.
    rows : array of int
        Which cells to keep, from select_stations(). All by default.
    T_wall, transition_reynolds
        See FlightCondition. The wall temperature only enters the gas
        properties in the boundary layer.
    attachment_line_limit : float
        See heating().

    Returns
    -------
    stations, history : pd.DataFrame
        With the columns of stations.csv and heating.csv.
    """
    flow = OffDesignFlow(M_design, 1.4, surface.flow_table["Theta (radians)"].iloc[-1])
    design = heating(surface, FlightCondition(M_design, 1000.0, 220.0), attachment_line_limit)
    rows = design.index.values if rows is None else np.asarray(rows)
    stations = design.loc[rows]
    ids = ["nose" if row.region == "nose" else f"{row.region}_{row.strip:03d}_{row.cell:03d}"
           for row in stations[["region", "strip", "cell"]].itertuples()]
    stations = stations.assign(station_id=ids, region=stations["region"].replace("nose", "leading_edge"))

    history = []
    for step in trajectory.itertuples():
        M = step.V_m_s / np.sqrt(1.4 * R_AIR * step.T_inf_K)
        condition = FlightCondition(M, step.p_inf_Pa, step.T_inf_K, T_wall=T_wall,
                                    transition_reynolds=transition_reynolds)
        try:
            table = heating(surface, condition, attachment_line_limit, flow, step.alpha_deg)
        except ValueError as error:
            raise ValueError(f"no heating at t = {step.t_s:g} s: {error}") from error
        history.append(table.loc[rows].assign(t_s=step.t_s, station_id=ids, q_rad_W_m2=0.0))
    return (stations[STATION_COLUMNS].reset_index(drop=True),
            pd.concat(history, ignore_index=True)[HEATING_COLUMNS])


def export_case(folder, surface, M_design, trajectory, stations=select_stations, notes="", **options):
    """
    Writes an aerotherm folder.

    Parameters
    ----------
    folder : str or Path
        Made if needed. Files of an earlier case in it are replaced.
    surface, M_design, trajectory
        See heating_history().
    stations : callable
        Picks rows from a heating() table. None exports every cell.
    notes : str
        Put in front of the standard list of limits in case.json.
    **options
        T_wall, transition_reynolds and attachment_line_limit, for heating_history().

    Returns
    -------
    Path
    """
    if len(trajectory) < 2:
        raise ValueError("a case needs two or more times")
    rows = None if stations is None else stations(heating(surface, FlightCondition(M_design, 1000.0, 220.0)))
    table, history = heating_history(surface, M_design, trajectory, rows, **options)
    used = {"T_wall": 1000.0, "transition_reynolds": 0.0, "attachment_line_limit": ATTACHMENT_LINE_LIMIT} | options
    settings = (f"SETTINGS. Design Mach {M_design:g}. Wall at {used['T_wall']:g} K for the gas properties only. "
                f"Turbulent above an edge Reynolds number of {used['transition_reynolds']:g} on the surfaces and an "
                f"attachment-line Reynolds number of {used['attachment_line_limit']:g} on the edge.")
    case = {
        "schema_version": SCHEMA_VERSION,
        "source": "HyPyRider",
        "commit": _commit(),
        "gas_model": f"perfect air, gamma = 1.4, R = {R_AIR:.4f} J/(kg K), Sutherland viscosity, h = 0 at 298.15 K",
        "heating_method": HEATING_METHOD,
        "frame": "Metres. Origin at the vertex of the design cone, x downstream along its axis, lower surface facing "
                 "-y, z toward the wingtip. One half of the vehicle; the other is its mirror image in z = 0.",
        "notes": " ".join(filter(None, [notes, settings, *LIMITS,
                                       EXPANSION_LIMIT if surface.upper is not None else ""])),
    }
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "case.json").write_text(json.dumps(case, indent=2) + "\n")
    for name, data in (("stations", table), ("trajectory", trajectory), ("heating", history)):
        data.to_csv(folder / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")
    return folder
