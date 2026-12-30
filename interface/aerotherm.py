"""aerotherm v0.1: file handoff between a vehicle aero code (HyPyRider) and a TPS code (ablate).

  python aerotherm.py check  CASE_DIR              validate a handoff folder
  python aerotherm.py ablate CASE_DIR OUT_DIR      write per-station inputs for today's ablate app

Needs only the standard library. Spec: README.md beside this file.
"""
import csv, json, math, sys
from pathlib import Path

VERSION = "0.1"
T_DATUM = 298.15  # K, h = 0 for air here
CASE_KEYS = ["schema_version", "source", "commit", "gas_model", "heating_method", "frame", "notes"]
COLS = {
    "stations.csv": ["station_id", "region", "x_m", "y_m", "z_m", "nx", "ny", "nz", "s_m", "R_nose_m"],
    "trajectory.csv": ["t_s", "altitude_m", "V_m_s", "alpha_deg", "p_inf_Pa", "T_inf_K"],
    "heating.csv": ["t_s", "station_id", "CH0_kg_m2_s", "h_r_J_kg", "p_w_Pa", "q_rad_W_m2", "bl_state"],
}
REGIONS = {"leading_edge", "lower", "upper", "coupon"}
STATES = {"laminar", "turbulent", "transitional", "prescribed"}
TEXT = {"station_id", "region", "bl_state"}


def read(case):
    """Return (case dict, {file: rows}, [errors]). Numbers are floats; blank cells are errors
    except R_nose_m, which is blank away from a leading edge."""
    case, err, data = Path(case), [], {}
    meta = json.loads((case / "case.json").read_text())
    err += [f"case.json: missing '{k}'" for k in CASE_KEYS if k not in meta]
    if meta.get("schema_version") != VERSION:
        err.append(f"case.json: schema_version must be '{VERSION}'")
    for name, cols in COLS.items():
        if not (case / name).exists():
            if name != "trajectory.csv":  # optional: coupon tests have none
                err.append(f"{name}: file missing")
            data[name] = []
            continue
        with open(case / name, newline="") as f:
            rd = csv.DictReader(f)
            if rd.fieldnames != cols:
                err.append(f"{name}: header must be {','.join(cols)}")
                data[name] = []
                continue
            rows = []
            for n, r in enumerate(rd, 2):
                for c in cols:
                    if c in TEXT:
                        continue
                    try:
                        r[c] = float(r[c])
                        if not math.isfinite(r[c]):
                            raise ValueError
                    except (TypeError, ValueError):
                        if c == "R_nose_m" and r[c] == "" and r["region"] != "leading_edge":
                            r[c] = None
                        else:
                            err.append(f"{name}:{n}: {c} is blank or not a finite number")
                            r[c] = None
                rows.append(r)
            data[name] = rows
    return meta, data, err


def check(case):
    """Return a list of problems; empty means the handoff is usable."""
    _, d, err = read(case)
    ids = [r["station_id"] for r in d["stations.csv"]]
    if len(set(ids)) != len(ids):
        err.append("stations.csv: duplicate station_id")
    for r in d["stations.csv"]:
        if r["region"] not in REGIONS:
            err.append(f"stations.csv: {r['station_id']}: region must be one of {sorted(REGIONS)}")
        n = [r["nx"], r["ny"], r["nz"]]
        if None not in n and abs(math.hypot(*n) - 1) > 1e-3:
            err.append(f"stations.csv: {r['station_id']}: normal is not unit length")
    by = by_station(d)
    for i in set(by) ^ set(ids):
        err.append(f"station '{i}' is not in both stations.csv and heating.csv")
    for i, rows in by.items():
        t = [r["t_s"] for r in rows]
        if None in t or len(t) < 2 or any(b <= a for a, b in zip(t, t[1:])):
            err.append(f"heating.csv: {i}: needs two or more strictly increasing times")
        for r in rows:
            for c in ("CH0_kg_m2_s", "p_w_Pa", "q_rad_W_m2"):
                if r[c] is not None and r[c] < 0:
                    err.append(f"heating.csv: {i}: {c} is negative at t={r['t_s']}")
            if r["bl_state"] not in STATES:
                err.append(f"heating.csv: {i}: bl_state must be one of {sorted(STATES)}")
    t = [r["t_s"] for r in d["trajectory.csv"]]
    if t and (None in t or any(b <= a for a, b in zip(t, t[1:]))):
        err.append("trajectory.csv: times must be strictly increasing")
    return err


def by_station(d):
    out = {}
    for r in d["heating.csv"]:
        out.setdefault(r["station_id"], []).append(r)
    return out


def to_ablate(rows, cp_e=1200.0, T_ref=300.0, sub=20):
    """(t, q_cw, T_r) for SurfaceEnergyBalanceBC, which rebuilds h0 = q_cw / (cp_e (T_r - T_ref)).

    q_cw is a product of two linear ramps, so each interval is split into `sub` pieces.
    Where the flow is off, or h_r is at or below the reference wall, the BC form is singular:
    q_cw is set to 0 and T_r holds its last usable value. The number of points with real
    heating lost that way is returned so that nothing is dropped silently.
    """
    out, lost, first = [], 0, next(
        (T_DATUM + r["h_r_J_kg"] / cp_e for r in rows
         if r["CH0_kg_m2_s"] > 0 and T_DATUM + r["h_r_J_kg"] / cp_e > T_ref + 1), T_ref + 1)
    last = first
    for a, b in zip(rows, rows[1:]):
        for k in range(sub):
            out.append([(1 - k / sub) * a[c] + k / sub * b[c] for c in ("t_s", "CH0_kg_m2_s", "h_r_J_kg")])
    out.append([rows[-1][c] for c in ("t_s", "CH0_kg_m2_s", "h_r_J_kg")])
    res = []
    for t, ch, h in out:
        T_r = T_DATUM + h / cp_e
        if ch > 0 and T_r > T_ref + 1:
            last = T_r
            res.append((t, ch * cp_e * (T_r - T_ref), T_r))
        else:
            lost += ch > 0
            res.append((t, 0.0, last))
    return res, lost


def main(a):
    if len(a) < 2 or a[0] not in ("check", "ablate") or (a[0] == "ablate" and len(a) < 3):
        sys.exit(__doc__)
    err = check(a[1])
    if err:
        sys.exit(f"NOT USABLE, {len(err)} problem(s):\n  " + "\n  ".join(err[:20]))
    print("OK")
    if a[0] == "ablate":
        _, d, _ = read(a[1])
        out = Path(a[2])
        out.mkdir(parents=True, exist_ok=True)
        for i, rows in by_station(d).items():
            res, lost = to_ablate(rows)
            for name, col, hdr in (("qcw", 1, "q_W_per_m2"), ("Tr", 2, "T_r_K")):
                with open(out / f"{i}_{name}.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["t_s", hdr])
                    w.writerows([[f"{r[0]:.6f}", f"{r[col]:.6f}"] for r in res])
            print(f"{i}: {len(res)} points, {lost} heated points not representable")
            if any(r["q_rad_W_m2"] for r in rows):
                print(f"{i}: WARNING q_rad is not zero and today's ablate has no input for it")


if __name__ == "__main__":
    main(sys.argv[1:])
