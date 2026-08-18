"""Post-processing of a solved pumpdown: throughput breakdown along the curve.

No new physics -- this just evaluates physics.terms() along a trajectory and
packages it for plotting (step 5) and diagnostics (step 6). All throughputs
are SI (Pa*m^3/s); convert at the plotting/reporting boundary.

Sign convention (matches physics.terms):
    pumping        gas removed from the chamber  = S_eff*(P - P_ult)
    leak, outgas   gas entering the chamber
    total_source   = leak + outgas
    net            = pumping - total_source  == -V*dP/dt   (removal minus supply)

At equilibrium pumping == total_source (net -> 0): the chamber can't fall any
faster than the sources let it. That balance is the whole diagnostic story.
"""

import numpy as np

from . import physics
from .system import SystemConfig


def breakdown(sys: SystemConfig, t, P) -> dict:
    """Throughput breakdown along (t, P). Returns dict of arrays [Pa*m^3/s]:
    'pumping', 'leak', 'outgassing', 'total_source', 'net'."""
    t = np.asarray(t, dtype=float)
    P = np.asarray(P, dtype=float)
    d = physics.terms(t, P, sys)
    pumping = np.broadcast_to(d["pumping"], t.shape).astype(float)
    leak = np.broadcast_to(d["leak"], t.shape).astype(float)
    outg = np.broadcast_to(d["outgassing"], t.shape).astype(float)
    total = leak + outg
    return {
        "pumping": pumping,
        "leak": leak,
        "outgassing": outg,
        "total_source": total,
        "net": pumping - total,
    }


def pumping_limited_end(t, pumping, total_source, ratio=2.0):
    """Time at which the system leaves the pumping-limited regime.

    Pressure falls monotonically, so pumping = S_eff*(P-P_ult) stays ABOVE the
    gas load the whole time and only ASYMPTOTICALLY merges onto it -- there is
    no sign crossing. We mark the transition heuristically as when pumping
    drops to `ratio`x the gas load (default 2x: at that point half the pumping
    goes to net removal, half to merely countering the sources). Returns the
    first such time [s], or None if it never gets that close in the window."""
    xs = crossings(t, pumping, ratio * np.asarray(total_source, dtype=float))
    return xs[0] if xs else None


def crossings(t, a, b):
    """Times where curve a crosses curve b (linear interp between samples).
    Used to locate regime transitions (e.g. pumping meeting the gas load,
    or outgassing meeting the leak). Returns a list of times [s]."""
    t = np.asarray(t, dtype=float)
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    out = []
    sign = np.sign(diff)
    idx = np.where(np.diff(sign) != 0)[0]
    for i in idx:
        d0, d1 = diff[i], diff[i + 1]
        if d1 == d0:
            continue
        frac = d0 / (d0 - d1)          # linear interpolation to the zero
        out.append(t[i] + frac * (t[i + 1] - t[i]))
    return out
