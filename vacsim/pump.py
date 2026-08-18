"""Pressure-dependent pump speed, S(P).

A real pump's speed is not constant. Datasheets give a few (pressure, speed)
points; the speed is roughly flat over the working range and rolls off at the
edges. We store the points in SI and interpolate.

TWO DELIBERATE CHOICES (see step-2 notes):

1. Interpolate in log10(P), not P. Speed is quoted across many decades
   (10, 1, 0.1, 0.01 mbar ...); linear-in-P interpolation would misweight the
   decades badly. Linear-in-log10(P) matches how the data is sampled.

2. Clamp outside the quoted range (hold the end values) rather than
   extrapolate -- np.interp does this by default. Extrapolating a fitted slope
   past the last datasheet point invents speed the pump does not have.

IMPORTANT -- what curve to supply. This must be the VOLUMETRIC (displacement)
speed S_vol: the flat plateau plus any HIGH-pressure rolloff. It must NOT
include the low-pressure dive to zero near ultimate pressure. The core ODE
already applies pumping as S_eff*(P - P_ult); the (P - P_ult) factor reproduces
the measured net-speed taper S_net = S_vol*(1 - P_ult/P) all by itself. Feeding
in a net curve that already dips to zero would double-count the low end.
"""

import numpy as np


class PumpCurve:
    """Volumetric pump speed S_vol(P), interpolated linearly in log10(P)."""

    def __init__(self, P_points, S_points):
        """P_points [Pa], S_points [m^3/s] -- datasheet points, any order."""
        P = np.asarray(P_points, dtype=float)
        S = np.asarray(S_points, dtype=float)
        if P.ndim != 1 or P.shape != S.shape:
            raise ValueError("P_points and S_points must be 1-D, same length")
        if np.any(P <= 0):
            raise ValueError("pressures must be positive (we take log10)")
        if np.any(S < 0):
            raise ValueError("speeds must be non-negative")
        # Sort ascending in pressure so np.interp gets a monotonic x-grid.
        order = np.argsort(P)
        self._logP = np.log10(P[order])
        self._S = S[order]

    def speed(self, P):
        """Speed at pressure P [Pa] -> [m^3/s]. Scalar or array. Clamped
        to the end values outside the quoted pressure range."""
        logP = np.log10(np.asarray(P, dtype=float))
        # np.interp clamps: returns self._S[0] below range, self._S[-1] above.
        return np.interp(logP, self._logP, self._S)

    # Convenience for a constant-speed pump expressed as a (degenerate) curve.
    @classmethod
    def constant(cls, S, P_lo=1e-8, P_hi=1e6):
        """A flat curve of value S over a wide pressure span [Pa]."""
        return cls([P_lo, P_hi], [S, S])
