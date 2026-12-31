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
Flaps, engine and pitch damping are not included.
"""
import numpy as np

from hypyrider.aerodynamics import analyze


def pitch(surface, condition, flow, alpha_deg=0.0, cg=None, step=0.5):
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
    here = analyze(surface, condition, flow, alpha_deg)
    below, above = (analyze(surface, condition, flow, alpha_deg + d) for d in (-step, step))
    CN_alpha, CA_alpha, Cm_alpha = ((above[name] - below[name]) / np.radians(2 * step) for name in ("CN", "CA", "Cm"))
    x, y = (None, here["y_centroid"]) if cg is None else (
        (here["x_centroid"], here["y_centroid"]) if isinstance(cg, str) and cg == "centroid" else cg)
    x_trim = (y * here["CA"] - here["Cm"]) / here["CN"]
    x_neutral = (y * CA_alpha - Cm_alpha) / CN_alpha
    x = x_trim if x is None else x
    return {**here, "x_trim": x_trim, "x_neutral": x_neutral, "x_cg": x, "y_cg": y, "static_margin": x_neutral - x,
            "Cm_cg": here["Cm"] + x * here["CN"] - y * here["CA"],
            "CN_alpha": CN_alpha, "Cm_alpha": Cm_alpha, "Cm_cg_alpha": -(x_neutral - x) * CN_alpha}
