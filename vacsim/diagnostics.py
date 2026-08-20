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


# ---------------------------------------------------------------------------
# Quantitative classifier (Gap-2 identity inverted). See step6 Part B.
# ---------------------------------------------------------------------------
#
# Backbone:  slope = -alpha * f_out / (1 + beta)   =>   f_out = -slope*(1+beta)/alpha
#
# INPUT BUCKETS (be explicit -- this is the whole honesty of the classifier):
#   MEASURED from the curve : the tail slope (via _tail_mask + _fit_slope).
#   REQUIRED to be told      : V and S_eff (for the quasi-static validity check
#                              tau = V/S_eff), alpha (assumed; default 1 metal),
#                              beta (assumed 0 unless supplied), optional P_ult.
#   INFERRED                 : f_out, the regime, and a confidence/validity flag.
#
# beta CANNOT be recovered from the curve alone: one measured slope is one
# equation in two unknowns (f_out, beta) for known alpha. It CAN be computed
# from the system model (pump curve + tube geometry) via
# analysis.speed_log_sensitivity -- see classify_system(). A curve-only user
# must assume it; assuming beta=0 on a tube-limited tail UNDERESTIMATES f_out by
# a factor 1/(1+beta) (e.g. beta=0.82 -> pure outgassing reads as f_out~0.55).

_LEAK_CUT = 0.2       # f_out below this -> leak-limited
_OUTGAS_CUT = 0.8     # f_out above this -> outgassing-limited
_FIT_DECADES = 0.7    # slope is fit over the LAST this-many decades of tail time
# High confidence for a beta=0 (curve-only) leak call requires a TRULY flat
# curve: f0 below this. Only then is the reading beta-insensitive -- an unknown
# beta up to ~1 could otherwise lift true f_out = f0*(1+beta) past _LEAK_CUT,
# turning a "confident leak" into a mislabelled mixed system.
_FLAT_FOUT = 0.1
# Below this slope-fit R^2 a CLAIMED (non-flat) slope is noise-dominated and the
# classifier bails to "insufficient data". Justified from the C4 sweep: the RMS
# f_out error crosses ~0.15 at R^2 ~ 0.24 (log-normal gauge scatter).
_R2_MIN = 0.25
# Largest plausible beta = d ln S_eff/d ln P from the conductance model: fully
# conductance-limited VISCOUS flow has C_visc ~ P^1 (Poiseuille) -> beta -> 1.
# That is the model ceiling (Gap 3 measured beta peaking ~0.82-0.92 approaching
# it). Used to bound f_out when beta is assumed rather than supplied.
_BETA_MAX = 1.0


def _fit_window(t, P, fit_decades=_FIT_DECADES):
    """Integer indices of the slope-fit window: the LATE part of the tail (last
    `fit_decades` of time). We report the CURRENT limiting mechanism (end of the
    curve), not a tail-average -- for a mixed system f_out varies over the tail
    (outgassing decays, leak does not), so averaging the whole tail biases the
    estimate toward the earlier, higher-outgassing part. Falls back to the full
    tail if the late window would be too small."""
    w = _tail_mask(t, P)
    idx = np.where(w)[0]
    tw = t[idx]
    late = tw >= tw[-1] / 10.0 ** fit_decades
    if late.sum() >= 8:
        idx = idx[late]
    return idx


@dataclass
class Classification:
    regime: str                 # leak-limited / outgassing-limited / mixed /
                                #   insufficient data
    f_out: float                # estimated outgassing fraction of the gas load
    leak_frac: float            # 1 - f_out
    slope: float                # measured log-log tail slope
    slope_r2: float             # fit quality of that slope
    alpha_assumed: float
    beta_assumed: float
    beta_source: str            # given / assumed_zero / computed_from_model
    confidence: str             # high / medium / low / none
    valid: bool
    notes: str
    leak_upper_bound: Optional[float] = None   # [Pa*m^3/s] largest leak the data
                                               #   cannot rule out (outgassing case)
    f_out_range: Optional[tuple] = None        # (lo, hi) f_out band when beta is
                                               #   assumed rather than supplied

    def report(self) -> str:
        lines = [
            f"regime      : {self.regime}",
            f"split       : {self.f_out*100:.0f}% outgassing / "
            f"{self.leak_frac*100:.0f}% leak",
            f"tail slope  : {self.slope:+.3f}  (R^2={self.slope_r2:.3f})",
            f"assumed     : alpha={self.alpha_assumed:g}, "
            f"beta={self.beta_assumed:g} ({self.beta_source})",
            f"confidence  : {self.confidence}   valid={self.valid}",
        ]
        if self.f_out_range is not None:
            lines.append(f"f_out range : [{self.f_out_range[0]:.2f}, "
                         f"{self.f_out_range[1]:.2f}] (beta unknown)")
        if self.leak_upper_bound is not None:
            lines.append(f"leak bound  : < {units.pam3s_to_mbarls(self.leak_upper_bound):.1e} "
                         f"mbar*L/s (any smaller leak is invisible now)")
        if self.notes:
            lines.append(f"notes       : {self.notes}")
        return "\n".join(lines)


def classify(t, P, V, S_eff, alpha=1.0, beta=None, P_ult=0.0,
             leak_cut=_LEAK_CUT, outgas_cut=_OUTGAS_CUT) -> Classification:
    """Classify the current limiting mechanism of a pumpdown curve.

    Args (see the INPUT BUCKETS note above):
        t, P    : the pumpdown curve [s], [Pa]      (MEASURED source)
        V       : chamber volume [m^3]              (REQUIRED)
        S_eff   : effective pumping speed [m^3/s]   (REQUIRED; for tau=V/S_eff)
        alpha   : outgassing decay exponent          (ASSUMED; 1 metal, 0.5 elast.)
        beta    : d ln S_eff/d ln P; None -> assume 0 (see classify_system to
                  compute it from a model)
        P_ult   : pump ultimate [Pa]; if given, flags the leak-vs-ultimate case
    """
    t = np.asarray(t, float); P = np.asarray(P, float)
    ok = (t > 0) & (P > 0)
    t, P = t[ok], P[ok]

    beta_source = "given" if beta is not None else "assumed_zero"
    b = 0.0 if beta is None else float(beta)

    idx = _fit_window(t, P)                # LATE part of the tail = current state
    tw, Pw = t[idx], P[idx]
    span = Pw.max() / Pw.min()
    slope, r2 = _fit_slope(tw, Pw)
    if span < _FLAT_SPAN:
        slope = min(slope, 0.0)          # essentially flat -> treat as slope 0

    f_out = float(np.clip(-slope * (1.0 + b) / alpha, 0.0, 1.0))
    f0 = float(np.clip(-slope / alpha, 0.0, 1.0))    # f_out if beta were 0

    # --- validity gates ---
    tau = V / S_eff
    t_rep = float(np.exp(np.mean(np.log(tw))))     # geo-mean time of the fit
    time_decades = np.log10(tw[-1] / tw[0]) if tw[0] > 0 else 0.0
    too_early = t_rep < 5.0 * tau                  # bulk of the fit must be t>>tau
    too_short = (idx.size < 8) or (time_decades < 0.2)
    near_ult = (P_ult > 0) and (Pw[-1] < 3.0 * P_ult)
    # Noise gate (C4): a CLAIMED non-flat slope (f0 >= _FLAT_FOUT) whose fit is
    # poor (R2 < _R2_MIN) is noise-dominated -> the f_out is unreliable. We do
    # NOT gate flat curves (f0 < _FLAT_FOUT): a leak reads slope~0 regardless of
    # R2, and noise scatter on a flat curve must not masquerade as insufficient.
    # _R2_MIN justified in C4: RMS f_out error crosses 0.15 at R2 ~ 0.24.
    noisy = (span >= _FLAT_SPAN) and (f0 >= _FLAT_FOUT) and (r2 < _R2_MIN)
    valid = not (too_early or too_short or near_ult or noisy)

    P_now, t_now = float(Pw[-1]), float(tw[-1])
    notes = []
    leak_upper_bound = None
    f_out_range = None
    if too_early:
        notes.append(f"tail starts at {tw[0]:.0f}s < 5*tau ({5*tau:.0f}s): "
                     f"still pump-limited, pump longer")
    if too_short:
        notes.append("tail too short/sparse to fit a slope")
    if near_ult:
        notes.append("end pressure near P_ult: leak vs ultimate "
                     "indistinguishable from shape (use rate-of-rise)")
    if noisy:
        notes.append(f"slope fit R2={r2:.2f} < {_R2_MIN}: gauge noise dominates "
                     f"the slope, f_out unreliable")

    if not valid:
        regime, confidence = "insufficient data", "none"
    else:
        if f_out < leak_cut:
            regime = "leak-limited"
        elif f_out > outgas_cut:
            regime = "outgassing-limited"
            # A leak is invisible until the outgassing load decays to it, i.e.
            # until the curve would flatten. Any leak whose floor sits below the
            # CURRENT pressure has not surfaced yet -> the data only bounds the
            # leak at the current gas load. (Computable from curve-only inputs:
            # P_now, S_eff, P_ult. A TIGHTER bound needs the slope's noise -> C4.)
            leak_upper_bound = S_eff * (P_now - P_ult)
            t10 = t_now * (10.0 ** (1.0 / alpha))       # when a 10%-load leak shows
            notes.append(
                f"outgassing-limited: a leak below the current "
                f"{units.pa_to_mbar(P_now):.1e} mbar is INVISIBLE now; the data "
                f"only bounds it at < the current gas load. A leak that is 10% of "
                f"that would surface at ~{t10/t_now:.0f}x the elapsed time "
                f"(t~{t10:.0f}s); a firmer bound needs the slope noise level")
        else:
            regime = "mixed"
        # confidence: beta only matters when the slope is non-trivial.
        if beta_source in ("given", "computed_from_model"):
            confidence = "high" if (r2 > 0.95 or span < _FLAT_SPAN) else "medium"
        else:  # assumed_zero -- beta only ever RAISES f_out, so:
            if f0 < _FLAT_FOUT:
                confidence = "high"       # truly flat -> leak, beta-insensitive
                notes.append("flat curve -> leak reading is beta-insensitive "
                             "(reliable even without beta)")
            elif f0 > outgas_cut:
                confidence = "medium"     # already at the outgassing ceiling
                notes.append("beta assumed 0, but the outgassing-limited label "
                             "is safe (beta only raises f_out); the split is a "
                             "lower bound")
            else:
                confidence = "low"        # mixed range: beta could flip the call
            # beta assumed and slope is non-trivial -> report the f_out BAND for
            # beta in [0, beta_max]. beta_max=1 is the model ceiling (viscous
            # C~P^1). The band collapses to a point when beta is SUPPLIED --
            # computed from the pump's S(P) curve and tube geometry via
            # analysis.speed_log_sensitivity (or classify_system), which the
            # system builder knows; no bench instrument is needed.
            f_out_range = (f0, float(min(1.0, f0 * (1.0 + _BETA_MAX))))
            notes.append(
                f"beta assumed 0 -> f_out in [{f_out_range[0]:.2f}, "
                f"{f_out_range[1]:.2f}] for beta in [0, {_BETA_MAX:g}] (viscous "
                f"ceiling); supply beta (pump S(P)+tube geometry) to collapse it")
        if alpha == 1.0:
            notes.append("alpha assumed 1.0 (metal); an elastomer (0.5) would "
                         "halve the outgassing estimate")
        if regime == "leak-limited" and P_ult <= 0:
            notes.append("flat: could be a leak OR the pump ultimate -- pass "
                         "P_ult or run a rate-of-rise test to distinguish")

    return Classification(
        regime=regime, f_out=f_out, leak_frac=1.0 - f_out,
        slope=float(slope), slope_r2=float(r2),
        alpha_assumed=float(alpha), beta_assumed=b, beta_source=beta_source,
        confidence=confidence, valid=valid, notes="; ".join(notes),
        leak_upper_bound=leak_upper_bound, f_out_range=f_out_range)


def classify_system(sys: SystemConfig, t, P) -> Classification:
    """Convenience: classify using beta and S_eff COMPUTED from the system model
    (pump curve + tube geometry) rather than assumed. This is the path available
    to someone who built the chamber; a user handed only a curve cannot take it
    and must fall back to classify() with an assumed beta."""
    t = np.asarray(t, float); P = np.asarray(P, float)
    ok = (t > 0) & (P > 0)
    tt, PP = t[ok], P[ok]
    idx = _fit_window(tt, PP)                        # same late window as classify
    P_rep = float(np.exp(np.mean(np.log(PP[idx]))))  # geo-mean pressure there
    S_eff = float(physics.effective_speed(P_rep, sys))
    beta = float(analysis.speed_log_sensitivity(sys, P_rep))
    alpha = sys.outgassing.alpha if sys.outgassing is not None else 1.0
    res = classify(t, P, V=sys.V, S_eff=S_eff, alpha=alpha, beta=beta,
                   P_ult=sys.P_ult)
    res.beta_source = "computed_from_model"
    return res
