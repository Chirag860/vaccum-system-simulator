"""Step 6 C3: wrong-alpha error, the alpha/f_out degeneracy, and mixed-alpha.

  1. f_out_est scales as alpha_true/alpha_assumed (both directions).
  2. Structural invisibility: two systems with different (alpha, f_out) but the
     SAME product give the SAME tail slope -> indistinguishable from shape.
  3. A mixed-alpha (metal + elastomer) tail has curvature (local slope drifts),
     unlike a single-alpha tail (constant slope).
  4. That curvature makes the single-alpha f_out ambiguous: a leak-free mix
     reads anywhere from "mixed" to "outgassing-limited" depending on assumed
     alpha -- a factor-~2 error no curve data resolves.
"""

import numpy as np

from vacsim import SystemConfig, run_pumpdown, units
from vacsim import diagnostics as dg
from vacsim.sources import Outgassing, MultiOutgassing

V, S, P_ULT, T_REF = 0.05, 0.05, units.mbar_to_pa(1e-9), 3600.0


def _system(alpha, f):
    og = Outgassing(units.outgas_rate_to_si(3e-8), units.cm2_to_m2(8000.0), alpha)
    Q = og.throughput(T_REF)
    Q_leak = 0.0 if f >= 1 else Q * (1 - f) / f
    return SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ULT, Q_leak=Q_leak, outgassing=og)


def test_wrong_alpha_scales_both_directions():
    # metal (true a=1), f_out=0.6: assuming a=0.5 doubles the estimate.
    sm = _system(1.0, 0.6)
    t, P = run_pumpdown(sm, 2 * T_REF, n_points=3000)
    assert np.isclose(dg.classify(t, P, V=V, S_eff=S, alpha=1.0).f_out, 0.6, atol=0.05)
    assert dg.classify(t, P, V=V, S_eff=S, alpha=0.5).f_out > 0.95    # ~1.2 clamped
    # elastomer (true a=0.5), f_out=0.6: assuming a=1 halves it.
    se = _system(0.5, 0.6)
    t, P = run_pumpdown(se, 2 * T_REF, n_points=3000)
    assert np.isclose(dg.classify(t, P, V=V, S_eff=S, alpha=0.5).f_out, 0.6, atol=0.05)
    assert np.isclose(dg.classify(t, P, V=V, S_eff=S, alpha=1.0).f_out, 0.3, atol=0.06)


def test_alpha_fout_degeneracy_same_slope():
    """(alpha=1, f_out=0.5) and (alpha=0.5, f_out=1.0) share alpha*f_out=0.5,
    so both produce a tail slope ~ -0.5 -- structurally indistinguishable."""
    t1, P1 = run_pumpdown(_system(1.0, 0.5), 2 * T_REF, n_points=3000)
    t2, P2 = run_pumpdown(_system(0.5, 1.0), 2 * T_REF, n_points=3000)
    s1 = dg.classify(t1, P1, V=V, S_eff=S).slope
    s2 = dg.classify(t2, P2, V=V, S_eff=S).slope
    assert np.isclose(s1, -0.5, atol=0.08)
    assert np.isclose(s2, -0.5, atol=0.08)
    assert abs(s1 - s2) < 0.06                      # same shape, different cause


def _slope_drift(sys, t_end):
    t, P = run_pumpdown(sys, t_end, n_points=8000)
    s = dg.loglog_slope(t, P)
    tail = (t > 500) & (t < t[-1])
    return float(np.nanmax(s[tail]) - np.nanmin(s[tail]))


def test_mixed_alpha_has_curvature_single_does_not():
    metal = Outgassing(units.outgas_rate_to_si(3e-8), units.cm2_to_m2(8000.0), 1.0)
    elast = Outgassing(units.outgas_rate_to_si(3e-7), units.cm2_to_m2(2000.0), 0.5)
    mix = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ULT,
                       outgassing=MultiOutgassing((metal, elast)))
    single = _system(1.0, 1.0)                      # pure metal, single power law
    assert _slope_drift(mix, 100 * 3600.0) > 0.15   # curvature present
    assert _slope_drift(single, 100 * 3600.0) < 0.05  # straight line


def test_mixed_alpha_makes_fout_ambiguous():
    metal = Outgassing(units.outgas_rate_to_si(3e-8), units.cm2_to_m2(8000.0), 1.0)
    elast = Outgassing(units.outgas_rate_to_si(3e-7), units.cm2_to_m2(2000.0), 0.5)
    sys = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ULT,   # NO leak: pure outgassing
                       outgassing=MultiOutgassing((metal, elast)))
    t, P = run_pumpdown(sys, 20000.0, n_points=6000)
    f_a1 = dg.classify(t, P, V=V, S_eff=S, alpha=1.0).f_out
    f_a05 = dg.classify(t, P, V=V, S_eff=S, alpha=0.5).f_out
    # leak-free, yet assuming alpha=1 reads a big "leak" fraction:
    assert f_a1 < 0.8                                # "mixed" -- false leak
    assert f_a05 > 0.95                              # "outgassing-limited"
    assert f_a05 - f_a1 > 0.3                        # factor-~2 ambiguity


def test_multi_outgassing_alpha_is_none():
    metal = Outgassing(1.0, 1.0, 1.0)
    mix = MultiOutgassing((metal, metal))
    assert mix.alpha is None                         # no single alpha for a mix
    assert np.isclose(mix.throughput(3600.0), 2 * metal.throughput(3600.0))
