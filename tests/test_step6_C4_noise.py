"""Step 6 C4: gauge noise and the R2 bail.

  1. A multiplicative calibration offset (constant) does not change the slope
     -> f_out unchanged. Log-normal scatter does change it.
  2. Heavy log-normal scatter drives the slope-fit R2 down; the classifier bails
     to "insufficient data" rather than reporting an unreliable f_out.
  3. A noisy FLAT leak still reads leak-limited -- the R2 bail must not fire on
     flat curves (slope ~ 0 regardless of R2).
"""

import numpy as np

from vacsim import SystemConfig, run_pumpdown, units
from vacsim import diagnostics as dg
from vacsim.sources import Outgassing

V, S, P_ULT, T_REF = 0.05, 0.05, units.mbar_to_pa(1e-9), 3600.0
_outg = Outgassing(units.outgas_rate_to_si(3e-8), units.cm2_to_m2(8000.0), 1.0)


def _gauge(t, P, dt, sigma, cal, seed):
    rng = np.random.default_rng(seed)
    tg = np.arange(dt, t[-1] + dt, dt)
    Pg = cal * np.interp(tg, t, P) * np.exp(sigma * rng.standard_normal(tg.shape))
    return tg, Pg


def test_calibration_offset_leaves_slope_and_fout():
    sys = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ULT, outgassing=_outg)
    t, P = run_pumpdown(sys, 2 * T_REF, n_points=6000)
    t0, P0 = _gauge(t, P, 2.0, 0.0, 1.0, 0)
    tc, Pc = _gauge(t, P, 2.0, 0.0, 0.5, 0)          # constant x0.5 offset
    r0 = dg.classify(t0, P0, V=V, S_eff=S, alpha=1.0)
    rc = dg.classify(tc, Pc, V=V, S_eff=S, alpha=1.0)
    assert np.isclose(r0.slope, rc.slope, atol=1e-6)
    assert np.isclose(r0.f_out, rc.f_out, atol=1e-6)


def test_heavy_scatter_bails_to_insufficient():
    sys = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ULT, outgassing=_outg)
    t, P = run_pumpdown(sys, 2 * T_REF, n_points=6000)
    bail = 0
    for s in range(20):
        tg, Pg = _gauge(t, P, 2.0, 0.5, 1.0, s)      # 50% log-normal scatter
        r = dg.classify(tg, Pg, V=V, S_eff=S, alpha=1.0)
        if r.regime == "insufficient data":
            bail += 1
    assert bail >= 10                                 # most heavily-noisy fits bail


def test_low_noise_does_not_bail():
    sys = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ULT, outgassing=_outg)
    t, P = run_pumpdown(sys, 2 * T_REF, n_points=6000)
    for s in range(10):
        tg, Pg = _gauge(t, P, 2.0, 0.05, 1.0, s)      # 5% scatter -> fine
        r = dg.classify(tg, Pg, V=V, S_eff=S, alpha=1.0)
        assert r.regime == "outgassing-limited"


def test_noisy_flat_leak_still_reads_leak():
    """The R2 bail must NOT fire on a flat curve: a leak reads slope~0 whatever
    R2 is, and noise scatter on a floor must not become 'insufficient'."""
    sys = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ULT,
                       Q_leak=_outg.throughput(T_REF))
    t, P = run_pumpdown(sys, 4 * T_REF, n_points=6000)
    good = 0
    for s in range(20):
        tg, Pg = _gauge(t, P, 2.0, 0.3, 1.0, s)       # 30% scatter on a flat floor
        r = dg.classify(tg, Pg, V=V, S_eff=S, alpha=1.0, P_ult=P_ULT)
        if r.regime == "leak-limited":
            good += 1
    assert good >= 16                                 # stays a leak despite noise
