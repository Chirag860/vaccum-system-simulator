"""Diagnose the limiting mechanism from a pumpdown curve -- the thing a vacuum
engineer reads off the shape of P(t).

Two independent diagnostics:

  1. diagnose(): the log-log TAIL SLOPE d(ln P)/d(ln t).
        slope ~  0     -> pressure flat  -> leak OR at pump ultimate (ambiguous!)
        slope ~ -0.5   -> outgassing, elastomer-like (alpha ~ 0.5)
        slope ~ -1     -> outgassing, metal-like     (alpha ~ 1)
        slope < -1.5   -> still pumping-limited (not yet at base)

  2. rate_of_rise(): the canonical bench test that resolves the ambiguity in
     case (1). Valve off the pump; a constant leak makes P rise LINEARLY, a
     decaying outgassing load makes the rise DECELERATE. The persistent
     (late-time) slope backs out Q_leak.

diagnose() works from (t, P) alone -- as if handed a measured curve with no
knowledge of the internals. When a SystemConfig is supplied it adds a
quantitative back-out and cross-checks the shape verdict against the known
term breakdown (used heavily in the tests).
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.integrate import cumulative_trapezoid

from . import physics, analysis, units
from .system import SystemConfig

# Slope classification bands (d ln P / d ln t over the tail).
_FLAT = -0.25          # above this -> effectively flat (leak / ultimate)
_ELAST_METAL = -0.75   # split between elastomer(~0.5) and metal(~1)
_PUMPING = -1.4        # below this -> still pumping-limited
_FLAT_SPAN = 1.3       # if P varies < this factor over the window -> flat


@dataclass
class Diagnosis:
    regime: str                 # human-readable classification
    slope: float                # fitted log-log tail slope
    r2: float                   # goodness of the power-law fit
    est_alpha: Optional[float]  # -slope, when outgassing-limited
    P_floor: Optional[float]    # [Pa] if flat, else None
    implied_Q_leak: Optional[float]  # [Pa*m^3/s] back-out if flat & sys known
    truth_dominant: Optional[str]    # ground-truth term, if sys known
    notes: str

    def report(self) -> str:
        lines = [f"regime      : {self.regime}",
                 f"tail slope  : {self.slope:+.2f}  (R^2={self.r2:.3f})"]
        if self.est_alpha is not None:
            lines.append(f"est. alpha  : {self.est_alpha:.2f}")
        if self.P_floor is not None:
            lines.append(f"floor P     : {units.pa_to_mbar(self.P_floor):.2e} mbar")
        if self.implied_Q_leak is not None:
            lines.append(f"implied leak: {units.pam3s_to_mbarls(self.implied_Q_leak):.2e} mbar*L/s")
        if self.truth_dominant is not None:
            lines.append(f"ground truth: {self.truth_dominant}-dominated")
        if self.notes:
            lines.append(f"note        : {self.notes}")
        return "\n".join(lines)


def loglog_slope(t, P):
    """Local slope d(ln P)/d(ln t), same length as inputs. Needs t,P > 0."""
    t = np.asarray(t, float)
    P = np.asarray(P, float)
    m = (t > 0) & (P > 0)
    s = np.full(t.shape, np.nan)
    s[m] = np.gradient(np.log(P[m]), np.log(t[m]))
    return s


def _fit_slope(t, P):
    """Least-squares slope and R^2 of ln P vs ln t."""
    x, y = np.log(t), np.log(P)
    A = np.vstack([x, np.ones_like(x)]).T
    (slope, _), res, *_ = np.linalg.lstsq(A, y, rcond=None)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - (res[0] / ss_tot) if res.size and ss_tot > 0 else 1.0
    return slope, float(r2)


def _tail_mask(t, P, steep=-1.5):
    """Boolean mask selecting the TAIL of the curve -- everything after the
    steep pumping-limited transient. We detect the transient on a smoothed,
    log-time-resampled slope: the pumping dive is near-vertical on log-log
    (slope << -1.5) while any tail (outgassing ~ -1/-0.5, or flat ~ 0) is
    shallow. The tail starts just after the last steep sample. A fixed
    time-window can't do this because the transient's duration varies wildly."""
    lt, lp = np.log(t), np.log(P)
    n = min(80, max(20, len(t)))
    grid = np.linspace(lt[0], lt[-1], n)
    lpg = np.interp(grid, lt, lp)
    s = np.gradient(lpg, grid)
    # smooth with a small box filter to kill sample noise
    k = 5
    s = np.convolve(s, np.ones(k) / k, mode="same")
    steep_idx = np.where(s < steep)[0]
    if steep_idx.size == 0:
        start_lt = grid[0]
    else:
        j = min(steep_idx[-1] + 1, n - 1)
        start_lt = grid[j]
    mask = lt >= start_lt
    if mask.sum() < 8:                       # ensure enough points to fit
        mask = np.arange(len(t)) >= max(0, len(t) - 8)
    return mask


def diagnose(t, P, sys: SystemConfig = None):
    """Diagnose the limiting mechanism from the tail of a pumpdown curve.

    The tail (the region after the steep pumping-limited transient) is detected
    from the curve's own shape -- see _tail_mask. Pass `sys` to add a
    quantitative leak back-out and a ground-truth cross-check."""
    t = np.asarray(t, float)
    P = np.asarray(P, float)
    ok = (t > 0) & (P > 0)
    t, P = t[ok], P[ok]

    w = _tail_mask(t, P)
    tw, Pw = t[w], P[w]

    span = Pw.max() / Pw.min()
    slope, r2 = _fit_slope(tw, Pw)

    est_alpha = None
    P_floor = implied_Q_leak = None
    notes = ""

    if span < _FLAT_SPAN or slope > _FLAT:
        regime = "leak-limited OR at pump ultimate (pressure ~flat)"
        P_floor = float(Pw[-1])
        notes = ("flat tail is ambiguous: a leak and the pump's ultimate look "
                 "identical here -- run a rate-of-rise test to distinguish")
        slope = min(slope, 0.0)
    elif slope > _ELAST_METAL:
        regime = "outgassing-limited (elastomer-like, alpha~0.5)"
        est_alpha = -slope
    elif slope > _PUMPING:
        regime = "outgassing-limited (metal-like, alpha~1)"
        est_alpha = -slope
    else:
        regime = "still pumping-limited (not yet at base pressure)"

    truth_dominant = None
    if sys is not None:
        # Quantitative back-out: at a flat floor, S_eff*(P_floor-P_ult) is the
        # total steady gas load; attribute it to a leak.
        if P_floor is not None:
            S_eff = float(physics.effective_speed(P_floor, sys))
            implied_Q_leak = S_eff * (P_floor - sys.P_ult)
            if sys.P_ult > 0 and P_floor <= 2.0 * sys.P_ult:
                notes = ("floor is ~P_ult: likely AT PUMP ULTIMATE, not a leak "
                         "(implied 'leak' back-out is unreliable here)")
        # Ground-truth cross-check from the known term breakdown.
        b = analysis.breakdown(sys, t, P)
        if b["total_source"][-1] <= 0:
            truth_dominant = "none (at ultimate)"
        elif b["leak"][-1] >= b["outgassing"][-1]:
            truth_dominant = "leak"
        else:
            truth_dominant = "outgassing"

    return Diagnosis(regime, float(slope), r2, est_alpha, P_floor,
                     implied_Q_leak, truth_dominant, notes)


def rate_of_rise(sys: SystemConfig, t0: float, duration: float, n: int = 200):
    """Simulate a rate-of-rise test: at absolute time t0 the pump is valved off
    (S_eff -> 0) and pressure rises under the gas load alone. Returns (tau, P)
    where tau is time since valve-close [s] and P is chamber pressure [Pa].

        V dP/dtau = Q_leak + Q_outgas(t0 + tau)

    Starts from the leak/ultimate floor (P_ult + steady load / S_eff)."""
    tau = np.linspace(0.0, duration, n)
    q_out = (sys.outgassing.throughput(t0 + tau) if sys.outgassing is not None
             else np.zeros_like(tau))
    q = sys.Q_leak + q_out                         # instantaneous gas load
    rise = cumulative_trapezoid(q, tau, initial=0.0) / sys.V
    # Start from the pre-close floor (best estimate of P just before valving off).
    S_eff0 = float(physics.effective_speed(sys.P_ult + 1e-30, sys)) or sys.S or 1.0
    P0 = sys.P_ult + (sys.Q_leak + q_out[0]) / max(S_eff0, 1e-30)
    return tau, P0 + rise


def analyze_rate_of_rise(tau, P, V):
    """From a rate-of-rise curve, back out the leak and judge linearity.

        implied_Q_leak = V * (persistent late-time slope dP/dtau)
        linear_r2      = R^2 of a straight-line fit over the whole curve

    HONEST LIMITATION: outgassing ~ 1/t never fully decays in a finite test, so
    implied_Q_leak is only an UPPER BOUND on the true leak -- residual
    outgassing inflates it. The reliable discriminator is CURVATURE: a real leak
    gives a straight rise (linear_r2 ~ 1); outgassing gives a concave,
    decelerating rise (linear_r2 < 1, and start_slope > late_slope)."""
    tau = np.asarray(tau, float)
    P = np.asarray(P, float)
    # Late-time slope (last third): outgassing has largely decayed, leaving leak.
    k = max(2, len(tau) // 3)
    late_slope = np.polyfit(tau[-k:], P[-k:], 1)[0]
    implied_Q_leak = V * late_slope
    # Whole-curve linearity.
    fit = np.polyfit(tau, P, 1)
    resid = P - np.polyval(fit, tau)
    ss_tot = np.sum((P - P.mean()) ** 2)
    linear_r2 = 1.0 - np.sum(resid ** 2) / ss_tot if ss_tot > 0 else 1.0
    return {"implied_Q_leak": implied_Q_leak, "linear_r2": float(linear_r2),
            "start_slope": float(np.polyfit(tau[:k], P[:k], 1)[0]),
            "late_slope": float(late_slope)}
