"""Validate the simulator against reference data / published methods.

Two kinds of reference:

  * ReferenceData: measured or published (t, P) points. validate() overlays the
    sim and reports fit metrics (RMS error in log10 P, worst decade, etc.).
    Ready for a digitized experimental pumpdown curve whenever one is supplied.

  * Published closed-form method: for a constant-speed pump the rough-vacuum
    pump-down time is the industry-standard equation
        t = (V / S) * ln[(p0 - p_ult) / (p - p_ult)]
    (Leybold "How to calculate pump-down time"; O'Hanlon, "A User's Guide to
    Vacuum Technology"). validate_roughing_time() checks the full numerical
    pipeline (LSODA + log-space) reproduces it.

Everything SI internally; convert at the reporting boundary.
"""

from dataclasses import dataclass, field

import numpy as np

from . import units
from .solver import run_pumpdown
from .system import SystemConfig


@dataclass
class ReferenceData:
    """A reference pumpdown curve to validate against."""
    name: str
    source: str                       # citation / URL
    t: np.ndarray                     # [s]
    P: np.ndarray                     # [Pa]
    notes: str = ""

    @classmethod
    def from_user_points(cls, name, source, t_s, P_mbar, notes=""):
        """Build from time [s] and pressure [mbar] points (user units)."""
        return cls(name, source, np.asarray(t_s, float),
                   units.mbar_to_pa(np.asarray(P_mbar, float)), notes)


@dataclass
class ValidationReport:
    name: str
    source: str
    rms_log_err: float                # RMS of log10(P_sim) - log10(P_ref)
    max_log_err: float                # worst single point, in decades
    median_rel_err: float             # median |P_sim-P_ref|/P_ref
    n_points: int
    extra: dict = field(default_factory=dict)

    def report(self) -> str:
        lines = [
            f"validation: {self.name}",
            f"source    : {self.source}",
            f"points    : {self.n_points}",
            f"RMS error : {self.rms_log_err:.3f} decades (log10 P)",
            f"worst pt  : {self.max_log_err:.3f} decades",
            f"median rel: {self.median_rel_err*100:.2f} %",
        ]
        for k, v in self.extra.items():
            lines.append(f"{k:10s}: {v}")
        return "\n".join(lines)


def _interp_logP(t_query, t, P):
    """Interpolate P onto t_query, linear in log10(P) (P spans decades)."""
    return 10.0 ** np.interp(t_query, t, np.log10(P))


def validate(sys: SystemConfig, ref: ReferenceData, n_points=4000, **run_kw):
    """Run the sim over the reference's time span and score the fit."""
    t_sim, P_sim = run_pumpdown(sys, ref.t[-1], n_points=n_points, **run_kw)
    P_at_ref = _interp_logP(ref.t, t_sim, P_sim)
    log_err = np.log10(P_at_ref) - np.log10(ref.P)
    rel = np.abs(P_at_ref - ref.P) / ref.P
    return ValidationReport(
        name=ref.name, source=ref.source,
        rms_log_err=float(np.sqrt(np.mean(log_err ** 2))),
        max_log_err=float(np.max(np.abs(log_err))),
        median_rel_err=float(np.median(rel)),
        n_points=len(ref.t),
    )


def time_to_pressure(t, P, p_target):
    """Numerical time at which P first falls to p_target [Pa] (interp in log P
    vs t). Returns np.nan if never reached."""
    P = np.asarray(P, float)
    below = np.where(P <= p_target)[0]
    if below.size == 0:
        return np.nan
    i = below[0]
    if i == 0:
        return float(t[0])
    # interpolate in (t, log P) between i-1 and i
    y0, y1 = np.log10(P[i - 1]), np.log10(P[i])
    ytar = np.log10(p_target)
    frac = (ytar - y0) / (y1 - y0)
    return float(t[i - 1] + frac * (t[i] - t[i - 1]))


def roughing_time_analytic(V, S, p0, p_ult, p_target):
    """Published closed-form rough-vacuum pump-down time [s]:
        t = (V/S) ln[(p0 - p_ult)/(p_target - p_ult)]
    Requires p_target > p_ult."""
    return (V / S) * np.log((p0 - p_ult) / (p_target - p_ult))


def validate_roughing_time(sys: SystemConfig, targets_pa, t_end=None):
    """Check the numerical pipeline reproduces the published closed-form
    pump-down time at each target pressure. Constant-speed pumps only.
    Returns (report_dict, sim_times, analytic_times)."""
    if sys.S is None:
        raise ValueError("roughing-time validation needs a constant-speed pump")
    targets = np.asarray(targets_pa, float)
    if t_end is None:
        # integrate a bit past the lowest target
        t_end = 1.5 * roughing_time_analytic(sys.V, sys.S, sys.P0, sys.P_ult,
                                             targets.min())
    t_sim, P_sim = run_pumpdown(sys, t_end, n_points=8000)
    sim_t = np.array([time_to_pressure(t_sim, P_sim, p) for p in targets])
    ana_t = roughing_time_analytic(sys.V, sys.S, sys.P0, sys.P_ult, targets)
    rel = np.abs(sim_t - ana_t) / ana_t
    return ({"max_rel_time_err": float(np.max(rel)),
             "tau_s": sys.V / sys.S}, sim_t, ana_t)
