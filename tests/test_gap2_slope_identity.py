"""Gap 2: the tail-slope identity as a test.

Derived: in the quasi-static tail (t >> V/S_eff, P >> P_ult),
    slope = d ln P / d ln t = -alpha * f_out / (1 + beta),
with f_out the outgassing fraction of the total gas load and
beta = d ln S_eff / d ln P. The simple claim slope = -alpha * f_out is beta = 0.

TOLERANCE JUSTIFICATION (Part A, beta = 0): the residual error is the neglected
quasi-static/transient term O(tau/t) = O(V/(S_eff*t)) and the P_ult offset
O(P_ult/P). Here tau/t ~ 1/3600 ~ 3e-4 and P_ult/P << 1e-3, so the identity
should hold to a few x 1e-4 -- consistent with the observed ~2e-4 max. We assert
5e-3 (absolute, in slope units): >10x the observed/expected residual, yet 20x
tighter than the beta-driven breakdown in Part B (~0.14), so the test cleanly
separates "holds" from "breaks."
"""

import numpy as np

from vacsim import SystemConfig, run_pumpdown, units
from vacsim import analysis, diagnostics as dg
from vacsim.sources import Outgassing
from vacsim.pump import PumpCurve

RTOL = 1e-6
ALPHA = 1.0
T_REF = 3600.0
TOL = 5e-3

_outg = Outgassing(q_ref=units.outgas_rate_to_si(3e-8),
                   area=units.cm2_to_m2(8000.0), alpha=ALPHA)
_Q_OUT_REF = _outg.throughput(T_REF)


def _measure(sys):
    t, P = run_pumpdown(sys, 2 * T_REF, n_points=6000, rtol=RTOL)
    i = int(np.argmin(np.abs(t - T_REF)))
    b = analysis.breakdown(sys, t, P)
    f_out = b["outgassing"][i] / b["total_source"][i]
    beta = analysis.speed_log_sensitivity(sys, P[i])
    slope = dg.loglog_slope(t, P)[i]
    return f_out, beta, float(slope)


def test_identity_holds_constant_pump_sweep():
    """beta ~ 0: measured slope == -alpha * f_out across fractions 0.1..0.95."""
    for f in (0.10, 0.30, 0.50, 0.70, 0.83, 0.95):
        Q_leak = _Q_OUT_REF * (1 - f) / f
        sys = SystemConfig(V=0.05, S=0.05, P0=1e5,
                           P_ult=units.mbar_to_pa(1e-9),
                           Q_leak=Q_leak, outgassing=_outg)
        f_out, beta, slope = _measure(sys)
        assert abs(beta) < 1e-6                       # confirm the clean case
        pred = analysis.predicted_tail_slope(ALPHA, f_out, 0.0)
        assert abs(slope - pred) < TOL, (f, f_out, slope, pred)


def test_identity_needs_beta_correction_when_speed_varies():
    """beta != 0: the simple identity BREAKS; the corrected one holds. This is
    the regime the user asked to have flagged."""
    curve = PumpCurve(
        [units.mbar_to_pa(p) for p in (1e-6, 1e-3, 1.0)],
        [units.lps_to_m3ps(s) for s in (10.0, 40.0, 60.0)],
    )
    f = 0.83
    Q_leak = _Q_OUT_REF * (1 - f) / f
    sys = SystemConfig(V=0.05, P0=1e5, P_ult=units.mbar_to_pa(1e-9),
                       Q_leak=Q_leak, outgassing=_outg, pump_curve=curve)
    f_out, beta, slope = _measure(sys)

    assert beta > 0.1                                        # S_eff varies here
    simple = analysis.predicted_tail_slope(ALPHA, f_out, 0.0)
    corrected = analysis.predicted_tail_slope(ALPHA, f_out, beta)
    assert abs(slope - simple) > 0.05                        # simple is wrong...
    assert abs(slope - corrected) < 2e-2                     # ...corrected holds


def test_predicted_tail_slope_formula():
    # unit check of the helper
    assert np.isclose(analysis.predicted_tail_slope(1.0, 0.8, 0.0), -0.8)
    assert np.isclose(analysis.predicted_tail_slope(0.5, 1.0, 0.0), -0.5)
    assert np.isclose(analysis.predicted_tail_slope(1.0, 0.8, 1.0), -0.4)
