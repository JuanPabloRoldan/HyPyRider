"""
Pitch stability of a waverider.

    flow = OffDesignFlow(M_design, gamma, theta_s)
    result = pitch(surface, condition, flow, alpha_deg=2.0)
    result["x_trim"]         # where the centre of gravity must be to fly there without flaps
    result["static_margin"]  # positive: the vehicle turns back by itself after a disturbance

Without flaps, a vehicle holds an angle of attack only if its centre of
gravity lies on the line of the air force. It holds it by itself only if the
centre of gravity is also ahead of the neutral point, the place about which the
moment does not change with the angle.

Distances are fractions of the length from the nose, on the top of the
centreline: x back, y up. The height of the centre of gravity matters little:
moving it by 0.01 moves x_trim by 0.01 times drag over lift, about 0.002.

Against NASA tunnel data at Mach 2.3 to 4.6, x_cp is within 0.01 and x_neutral
within 0.016. So a static margin below about 0.02 is not certain to be stable.
Engine and pitch damping are not included.

With flaps the centre of gravity is free, within what they can balance:

    trim_with_flap(surface, condition, flow, Flap(chord=0.1), cg=(0.62, -0.03), lift=1e5)

finds the angle of attack and the flap deflection together.
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar

from hypyrider.aerodynamics import analyze


def _centre_of_gravity(result, cg):
    return (result["x_centroid"], result["y_centroid"]) if isinstance(cg, str) and cg == "centroid" else cg


def pitch(surface, condition, flow, alpha_deg=0.0, cg=None, step=0.5, flap=None):
    """
    Forces, moments and static stability at one angle of attack.

    Parameters
    ----------
    surface, condition, flow, alpha_deg
        As for analyze().
    cg : tuple of float, or "centroid"
        Centre of gravity (x, y). "centroid" is that of the volume, for a
        uniform density. By default it lies at the height of the centroid and
        where the vehicle is balanced.
    step : float
        Change of the angle of attack for the slopes, in degrees.
    flap : Flap
        Held at its deflection, see hypyrider.flaps.

    Returns
    -------
    dict of float
        That of analyze(), plus

        x_trim         centre of gravity that balances the vehicle, at the given height
        x_neutral      neutral point, at the given height
        x_cg, y_cg     centre of gravity
        static_margin  x_neutral - x_cg; stable if positive
        Cm_cg          moment left to balance, positive nose-up, as Cm but about the centre of gravity
        CN_alpha, Cm_alpha, Cm_cg_alpha
                       slopes per radian; Cm_alpha about the nose
    """
    here = analyze(surface, condition, flow, alpha_deg, flap=flap)
    below, above = (analyze(surface, condition, flow, alpha_deg + d, flap=flap) for d in (-step, step))
    CN_alpha, CA_alpha, Cm_alpha = ((above[name] - below[name]) / np.radians(2 * step) for name in ("CN", "CA", "Cm"))
    x, y = (None, here["y_centroid"]) if cg is None else _centre_of_gravity(here, cg)
    x_trim = (y * here["CA"] - here["Cm"]) / here["CN"]
    x_neutral = (y * CA_alpha - Cm_alpha) / CN_alpha
    x = x_trim if x is None else x
    return {**here, "x_trim": x_trim, "x_neutral": x_neutral, "x_cg": x, "y_cg": y, "static_margin": x_neutral - x,
            "Cm_cg": here["Cm"] + x * here["CN"] - y * here["CA"],
            "CN_alpha": CN_alpha, "Cm_alpha": Cm_alpha, "Cm_cg_alpha": -(x_neutral - x) * CN_alpha}


def trim_with_flap(surface, condition, flow, flap, cg, lift=None, alpha_deg=None, lowest=-4.0, highest=12.0,
                   largest_deflection=20.0):
    """
    Flap deflection that balances the vehicle, together with the angle of attack.

    Parameters
    ----------
    surface, condition, flow
        As for analyze().
    flap : Flap
        Its own deflection is ignored.
    cg : tuple of float, or "centroid"
        Centre of gravity, see pitch().
    lift : float
        Lift of the whole vehicle in newtons, flaps included.
    alpha_deg : float
        Angle of attack, instead of a lift. With neither, the vehicle flies at
        the best lift-to-drag ratio it has while balanced.
    lowest, highest : float
        Range of angles of attack to search, in degrees.
    largest_deflection : float
        Either way, in degrees.

    Returns
    -------
    dict
        That of pitch(), plus alpha_deg and deflection_deg. The static margin
        is that with the flap held still.

    Raises
    ------
    ValueError
        If the flap cannot balance the vehicle, or the lift is out of reach.
    """
    if lift is not None and alpha_deg is not None:
        raise ValueError("give a lift or an angle of attack, not both")

    def moment(deflection, alpha):
        result = analyze(surface, condition, flow, alpha, flap=flap.deflected(deflection))
        x, y = _centre_of_gravity(result, cg)
        return result["Cm"] + x * result["CN"] - y * result["CA"]

    def balance(alpha):
        """
        Deflection, and by how much of Cm the flap falls short. The moment only
        falls with the deflection, so the two ends show if there is a balance.
        """
        up, down = moment(-largest_deflection, alpha), moment(largest_deflection, alpha)
        if up < 0 or down > 0:
            return (-largest_deflection, up) if up < 0 else (largest_deflection, down)
        return brentq(moment, -largest_deflection, largest_deflection, args=(alpha,), xtol=1e-3), 0.0

    def balanced(alpha):
        deflection, short = balance(alpha)
        return {**analyze(surface, condition, flow, alpha, flap=flap.deflected(deflection)),
                "deflection_deg": deflection, "short": short}

    if alpha_deg is not None:
        alpha = alpha_deg
    elif lift is None:
        def cost(alpha):
            result = balanced(alpha)
            return -result["L_D"] if not result["short"] else 100 + 1e4 * abs(result["short"])
        grid = np.linspace(lowest, highest, 9)
        costs = [cost(a) for a in grid]
        k = int(np.argmin(costs))
        alpha = minimize_scalar(cost, bounds=(grid[max(k - 1, 0)], grid[min(k + 1, 8)]), method="bounded",
                                options={"xatol": 0.01}).x
    else:
        def excess(alpha):
            result = balanced(alpha)
            return result["CL"] * condition.dynamic_pressure * result["planform_area"] / lift - 1
        if excess(lowest) > 0 or excess(highest) < 0:
            raise ValueError(f"at Mach {condition.M:g} no angle of attack from {lowest:g} to {highest:g} deg "
                             f"gives a lift of {lift:g} N")
        alpha = brentq(excess, lowest, highest, xtol=1e-3)
    deflection, short = balance(alpha)
    if short:
        raise ValueError(f"at Mach {condition.M:g} and {alpha:.1f} deg the flap cannot balance the vehicle within "
                         f"{largest_deflection:g} deg; Cm about the centre of gravity is still {short:+.4f}")
    return {**pitch(surface, condition, flow, alpha, cg, flap=flap.deflected(deflection)),
            "alpha_deg": float(alpha), "deflection_deg": float(deflection)}
