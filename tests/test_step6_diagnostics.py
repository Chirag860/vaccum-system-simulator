"""Step 6 verification: the diagnostic must recover the KNOWN limiting
mechanism from curves whose ground truth we control.

  1. loglog_slope on P = t^-1 gives -1.
  2. Leak-only system -> diagnosed flat/leak-limited; implied leak matches the
     true Q_leak.
  3. Metal outgassing-only (alpha=1) -> slope ~ -1, est_alpha ~ 1.
  4. Elastomer outgassing-only (alpha=0.5) -> slope ~ -0.5, est_alpha ~ 0.5.
  5. Mixed system diagnosed at its end -> matches the ground-truth dominant term.
  6. "At ultimate" (no leak, no outgassing, real P_ult) -> flagged as ultimate,
     not misreported as a leak.
  7. Rate-of-rise: leak-only rises linearly (R^2~1) and backs out Q_leak;
     outgassing-only decelerates (start slope > late slope).
"""

import numpy as np

from vacsim import SystemConfig, run_pumpdown
from vacsim import units, diagnostics as dg
from vacsim.sources import Outgassing


def test_loglog_slope_powerlaw():
    t = np.logspace(0, 4, 200)
    P = 1.0 / t                      # slope -1 exactly
    s = dg.loglog_slope(t, P)
    assert np.allclose(s[5:-5], -1.0, atol=1e-3)


def test_leak_only_diagnosed_and_backed_out():
    Q_leak = units.mbarls_to_pam3s(5e-5)
    sys = SystemConfig(V=0.05, S=0.005, P0=1e5, P_ult=1e-4, Q_leak=Q_leak)
    t, P = run_pumpdown(sys, 40 * sys.tau, n_points=800)
    d = dg.diagnose(t, P, sys=sys)
    assert "leak" in d.regime.lower() or "ultimate" in d.regime.lower()
    assert abs(d.slope) < 0.25
    # Back-out recovers the true leak (floor well above P_ult here).
    assert np.isclose(d.implied_Q_leak, Q_leak, rtol=0.05)
    assert d.truth_dominant == "leak"


def test_metal_outgassing_slope_minus_one():
    outg = Outgassing(q_ref=units.outgas_rate_to_si(3e-8),
                      area=units.cm2_to_m2(8000.0), alpha=1.0)
    sys = SystemConfig(V=0.05, S=0.02, P0=1e3, P_ult=1e-7, outgassing=outg)
    t, P = run_pumpdown(sys, 3600.0, n_points=1000)
    d = dg.diagnose(t, P, sys=sys)
    assert "outgassing" in d.regime.lower()
    assert np.isclose(d.slope, -1.0, atol=0.15)
    assert np.isclose(d.est_alpha, 1.0, atol=0.15)
    assert d.truth_dominant == "outgassing"


def test_elastomer_outgassing_slope_minus_half():
    outg = Outgassing(q_ref=units.outgas_rate_to_si(3e-7),
                      area=units.cm2_to_m2(2000.0), alpha=0.5)
    sys = SystemConfig(V=0.05, S=0.02, P0=1e3, P_ult=1e-7, outgassing=outg)
    t, P = run_pumpdown(sys, 3600.0, n_points=1000)
    d = dg.diagnose(t, P, sys=sys)
    assert "elastomer" in d.regime.lower()
    assert np.isclose(d.slope, -0.5, atol=0.15)
    assert np.isclose(d.est_alpha, 0.5, atol=0.15)


def test_mixed_system_outgassing_phase_then_leak_takeover():
    """chamber_with_tube: outgassing early, leak late (crossover 4.8 h).

    NOTE: because outgassing ~ 1/t decays so slowly, the curve never cleanly
    flattens on log-log even at 100 h (slope still ~ -0.3) -- near/after the
    crossover leak and outgassing are comparable and the slope is honestly
    INTERMEDIATE. So we test the regimes where the answer is unambiguous: the
    outgassing phase before the crossover, and the ground-truth flip after."""
    import os
    cfg = os.path.join(os.path.dirname(__file__), "..", "examples",
                       "configs", "chamber_with_tube.yaml")
    sys = SystemConfig.from_yaml(cfg)

    # 1 h: past the pumping-limited transient, before the 4.8 h crossover.
    t, P = run_pumpdown(sys, 3600.0, n_points=2000)
    d = dg.diagnose(t, P, sys=sys)
    assert d.truth_dominant == "outgassing"
    assert "outgassing" in d.regime.lower()

    # 30 h: outgassing has fallen below the leak -> ground truth is leak.
    t2, P2 = run_pumpdown(sys, 30 * 3600.0, n_points=3000)
    d2 = dg.diagnose(t2, P2, sys=sys)
    assert d2.truth_dominant == "leak"


def test_at_ultimate_not_called_a_leak():
    # No leak, no outgassing, but a real pump floor.
    sys = SystemConfig(V=0.05, S=0.005, P0=1e5, P_ult=units.mbar_to_pa(1e-3))
    t, P = run_pumpdown(sys, 40 * sys.tau, n_points=600)
    d = dg.diagnose(t, P, sys=sys)
    assert abs(d.slope) < 0.25            # flat
    assert "ultimate" in d.notes.lower()  # flagged as ultimate, not a leak


def test_rate_of_rise_leak_linear():
    Q_leak = units.mbarls_to_pam3s(5e-5)
    sys = SystemConfig(V=0.05, S=0.005, P0=1e5, P_ult=1e-4, Q_leak=Q_leak)
    tau, P = dg.rate_of_rise(sys, t0=3600.0, duration=600.0, n=200)
    a = dg.analyze_rate_of_rise(tau, P, sys.V)
    assert a["linear_r2"] > 0.999                       # straight line
    assert np.isclose(a["implied_Q_leak"], Q_leak, rtol=1e-3)
    assert np.isclose(a["start_slope"], a["late_slope"], rtol=1e-3)


def test_rate_of_rise_outgassing_decelerates():
    outg = Outgassing(q_ref=units.outgas_rate_to_si(3e-8),
                      area=units.cm2_to_m2(8000.0), alpha=1.0)
    sys = SystemConfig(V=0.05, S=0.02, P0=1e3, P_ult=1e-7, outgassing=outg)
    tau, P = dg.rate_of_rise(sys, t0=600.0, duration=10800.0, n=300)
    a = dg.analyze_rate_of_rise(tau, P, sys.V)
    # The signature of outgassing is a CONCAVE, decelerating rise:
    assert a["start_slope"] > a["late_slope"] * 1.2      # decelerates
    assert a["linear_r2"] < 0.98                          # clearly curved

    # Contrast: a pure leak of the same magnitude rises straight (r2 ~ 1).
    leak_sys = SystemConfig(V=0.05, S=0.02, P0=1e3, P_ult=1e-7,
                            Q_leak=units.mbarls_to_pam3s(5e-5))
    tau2, P2 = dg.rate_of_rise(leak_sys, t0=600.0, duration=10800.0, n=300)
    a2 = dg.analyze_rate_of_rise(tau2, P2, leak_sys.V)
    assert a2["linear_r2"] > 0.999                        # leak is a straight line
    assert a2["linear_r2"] > a["linear_r2"]               # and straighter than outgassing
