"""Step 6, Part B: the leak/outgassing classifier.

Verifies the identity-inversion classifier and, crucially, that its stated
COSTS are the real ones:
  - leak curve -> leak-limited; outgassing curve -> outgassing-limited
  - the structured result is populated
  - assuming beta=0 on a tube-limited tail underestimates f_out by 1/(1+beta)
  - assuming the wrong alpha scales f_out by alpha_true/alpha_assumed
  - too-early / too-short curves return "insufficient data"
  - a flat leak curve is beta-insensitive (high confidence with assumed beta)
"""

import numpy as np

from vacsim import SystemConfig, run_pumpdown, units, physics
from vacsim import diagnostics as dg, analysis
from vacsim.conductance import Tube
from vacsim.gas import AIR_20C
from vacsim.sources import Outgassing

V, S, P_ult = 0.05, 0.05, units.mbar_to_pa(1e-9)
T_REF = 3600.0
_outg = Outgassing(q_ref=units.outgas_rate_to_si(3e-8),
                   area=units.cm2_to_m2(8000.0), alpha=1.0)
_Q1h = _outg.throughput(T_REF)


def test_leak_curve_classified_leak_limited():
    sys = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ult, Q_leak=_Q1h)
    t, P = run_pumpdown(sys, 2 * T_REF, n_points=3000)
    r = dg.classify(t, P, V=V, S_eff=S, alpha=1.0, P_ult=P_ult)
    assert r.regime == "leak-limited"
    assert r.f_out < 0.2
    assert r.valid and r.confidence == "high"   # flat -> beta-insensitive
    assert np.isclose(r.leak_frac, 1 - r.f_out)


def test_outgassing_curve_classified_outgassing_limited():
    sys = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ult, outgassing=_outg)
    t, P = run_pumpdown(sys, 2 * T_REF, n_points=3000)
    r = dg.classify(t, P, V=V, S_eff=S, alpha=1.0)
    assert r.regime == "outgassing-limited"
    assert r.f_out > 0.8
    assert np.isclose(r.slope, -1.0, atol=0.1)


def test_result_is_structured():
    sys = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ult, outgassing=_outg)
    t, P = run_pumpdown(sys, 2 * T_REF, n_points=2000)
    r = dg.classify(t, P, V=V, S_eff=S)
    for field in ("regime", "f_out", "leak_frac", "slope", "slope_r2",
                  "alpha_assumed", "beta_assumed", "beta_source",
                  "confidence", "valid", "notes"):
        assert hasattr(r, field)
    assert r.beta_source == "assumed_zero"
    assert isinstance(r.report(), str)


def _tube_limited_outgassing():
    outg = Outgassing(q_ref=units.outgas_rate_to_si(5e-5),
                      area=units.cm2_to_m2(10000.0), alpha=1.0)
    sys = SystemConfig(V=0.05, P0=1e5, P_ult=units.mbar_to_pa(1e-6),
                       outgassing=outg, S=10 * units.M3_PER_L,
                       tube=Tube(0.010, 1.000), gas=AIR_20C)
    t, P = run_pumpdown(sys, 2 * T_REF, n_points=6000, rtol=1e-6)
    return sys, t, P


def test_beta_zero_cost_matches_one_over_one_plus_beta():
    sys, t, P = _tube_limited_outgassing()   # pure outgassing => f_out_true = 1
    i = int(np.argmin(np.abs(t - T_REF)))
    beta_true = analysis.speed_log_sensitivity(sys, P[i])
    S_eff = float(physics.effective_speed(P[i], sys))

    r0 = dg.classify(t, P, V=sys.V, S_eff=S_eff, alpha=1.0)   # beta assumed 0
    rm = dg.classify_system(sys, t, P)                        # beta from model
    assert np.isclose(r0.f_out, 1.0 / (1.0 + beta_true), rtol=0.15)
    assert r0.confidence == "low"            # honestly flags its own unreliability
    assert rm.f_out > 0.9 and rm.regime == "outgassing-limited"
    assert rm.beta_source == "computed_from_model" and rm.confidence == "high"


def test_wrong_alpha_scales_f_out():
    outg = Outgassing(q_ref=units.outgas_rate_to_si(3e-7),
                      area=units.cm2_to_m2(2000.0), alpha=0.5)   # elastomer
    sys = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ult, outgassing=outg)
    t, P = run_pumpdown(sys, 2 * T_REF, n_points=3000)
    r_wrong = dg.classify(t, P, V=V, S_eff=S, alpha=1.0)   # assume metal
    r_right = dg.classify(t, P, V=V, S_eff=S, alpha=0.5)   # correct
    assert np.isclose(r_wrong.f_out, 0.5, atol=0.1)        # halved
    assert r_right.f_out > 0.9


def test_too_early_curve_is_insufficient_data():
    # Slow pump (tau = V/S = 10 s); stop at 40 s -> still in the pump-limited
    # dive, nowhere near a quasi-static tail.
    sys = SystemConfig(V=0.05, S=0.005, P0=1e5, P_ult=units.mbar_to_pa(1e-4),
                       Q_leak=_Q1h)
    t, P = run_pumpdown(sys, 40.0, n_points=200)
    r = dg.classify(t, P, V=0.05, S_eff=0.005)
    assert not r.valid
    assert r.regime == "insufficient data"


def test_fout_range_brackets_truth_and_collapses_with_beta():
    """When beta is assumed, classify reports the f_out band [f0, min(1,2*f0)];
    the true f_out must lie inside it, and supplying beta collapses it (None)."""
    outg = Outgassing(units.outgas_rate_to_si(5e-5), units.cm2_to_m2(10000.0), 1.0)
    f_true = 0.6
    sys = SystemConfig(V=0.05, P0=1e5, P_ult=units.mbar_to_pa(1e-6),
                       Q_leak=outg.throughput(T_REF) * (1 - f_true) / f_true,
                       outgassing=outg, S=10 * units.M3_PER_L,
                       tube=Tube(0.010, 1.000), gas=AIR_20C)
    t, P = run_pumpdown(sys, 2 * T_REF, n_points=6000, rtol=1e-6)
    r0 = dg.classify(t, P, V=sys.V, S_eff=10 * units.M3_PER_L)   # beta assumed
    lo, hi = r0.f_out_range
    assert lo <= f_true <= hi                     # band brackets the truth
    assert np.isclose(hi, min(1.0, 2 * lo))       # beta_max = 1 (viscous ceiling)
    rm = dg.classify_system(sys, t, P)            # beta supplied
    assert rm.f_out_range is None                 # collapses to a point


def test_confidence_never_high_before_estimate_is_good():
    """C2 safety property: across increasing record lengths, whenever the
    classifier returns HIGH confidence the estimate must already be accurate.
    A high-confidence-but-wrong answer is the worst failure mode."""
    sys = SystemConfig(V=0.05, S=0.05, P0=1e5, P_ult=units.mbar_to_pa(1e-9),
                       Q_leak=5e-4)                       # pure leak, f_out=0
    t, P = run_pumpdown(sys, 2000.0, n_points=20000)      # tau = 1 s
    for k in (10, 20, 30, 50, 80, 120, 200, 500):
        m = t <= k * 1.0
        if m.sum() < 10:
            continue
        r = dg.classify(t[m], P[m], V=0.05, S_eff=0.05,
                        P_ult=units.mbar_to_pa(1e-9))
        if r.confidence == "high":
            assert abs(r.f_out - 0.0) < 0.1, (k, r.f_out)   # true f_out = 0


def test_flat_leak_is_beta_insensitive_high_confidence():
    sys = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ult, Q_leak=_Q1h)
    t, P = run_pumpdown(sys, 2 * T_REF, n_points=3000)
    # even without beta and even with a deliberately wrong beta, a flat curve
    # reads as a leak (slope ~ 0 => f_out ~ 0 regardless of beta).
    r_assume = dg.classify(t, P, V=V, S_eff=S)                  # beta assumed 0
    r_wrongb = dg.classify(t, P, V=V, S_eff=S, beta=5.0)        # absurd beta
    assert r_assume.regime == "leak-limited" and r_assume.confidence == "high"
    assert r_wrongb.regime == "leak-limited"                   # unchanged
