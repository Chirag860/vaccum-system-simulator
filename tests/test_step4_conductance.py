"""Step 4 verification: tube conductance, regime blending, series throttling.

Physical checks:
  1. Molecular long-tube formula reproduces the textbook air value
     C[L/s] = 12.1 * d^3/L (d,L in cm).
  2. Molecular conductance is pressure-INDEPENDENT; viscous is ∝ P and ∝ d^4.
  3. Mean free path: lambda*P ~ 6.6e-3 Pa*m for air (standard value).
  4. Regime weight: 0 at high P (viscous), 1 at low P (molecular), monotonic,
     and the blended C is continuous across the whole range.
  5. Series law limits: C>>S -> S_eff≈S_pump; C<<S -> S_eff≈C; always
     S_eff <= min(S_pump, C).
  6. A restrictive tube slows the pumpdown vs no tube; a fat tube recovers the
     no-tube result. Gas conservation still holds with a tube.
  7. No tube => S_eff exactly equals the pump speed (back-compat with step 3).
"""

import os

import numpy as np

from vacsim import SystemConfig, run_pumpdown
from vacsim import units, physics
from vacsim.conductance import (
    Tube, molecular_conductance_long, molecular_conductance,
    viscous_conductance, tube_conductance, molecular_weight, knudsen, series,
)
from vacsim.gas import AIR_20C

CFG_DIR = os.path.join(os.path.dirname(__file__), "..", "examples", "configs")


def test_molecular_long_matches_textbook_air():
    # d=10 cm, L=100 cm -> 12.1 * 10^3/100 = 121 L/s for air at 20 C.
    tube = Tube(d=0.10, L=1.00)
    C = molecular_conductance_long(tube, AIR_20C)   # m^3/s
    assert np.isclose(units.m3ps_to_lps(C), 121.0, rtol=0.02)


def test_molecular_is_pressure_independent():
    tube = Tube(d=0.04, L=0.5)
    C1 = molecular_conductance(tube, AIR_20C)
    # It takes no P argument; confirm the viscous one DOES scale with P.
    Cv1 = viscous_conductance(1.0, tube, AIR_20C)
    Cv2 = viscous_conductance(10.0, tube, AIR_20C)
    assert np.isclose(Cv2 / Cv1, 10.0, rtol=1e-12)     # viscous ∝ P
    assert C1 > 0


def test_viscous_scales_as_d4():
    L, P = 0.5, 100.0
    Ca = viscous_conductance(P, Tube(d=0.02, L=L), AIR_20C)
    Cb = viscous_conductance(P, Tube(d=0.04, L=L), AIR_20C)
    assert np.isclose(Cb / Ca, 2.0 ** 4, rtol=1e-12)   # (2x diameter)^4 = 16


def test_mean_free_path_air_constant():
    # lambda * P should be ~6.6e-3 Pa*m independent of P.
    for P in (1.0, 100.0, 1e4):
        assert np.isclose(AIR_20C.mean_free_path(P) * P, 6.6e-3, rtol=0.05)


def test_regime_weight_limits_and_monotonic():
    tube = Tube(d=0.04, L=0.5)
    w_hi = molecular_weight(1e5, tube, AIR_20C)   # atmosphere -> viscous
    w_lo = molecular_weight(1e-3, tube, AIR_20C)  # high vacuum -> molecular
    assert w_hi < 1e-3
    assert w_lo > 1 - 1e-3
    # Monotonic increasing as P falls.
    Ps = np.logspace(5, -3, 50)
    w = molecular_weight(Ps, tube, AIR_20C)
    assert np.all(np.diff(w) >= -1e-12)


def test_blended_conductance_continuous():
    tube = Tube(d=0.04, L=0.5)
    Ps = np.logspace(5, -4, 2000)
    C = tube_conductance(Ps, tube, AIR_20C)
    # No jumps: successive ratios stay close to 1 on a fine grid.
    ratio = C[1:] / C[:-1]
    assert np.all(ratio < 1.05) and np.all(ratio > 0.95)
    assert np.all(C > 0)


def test_series_limits():
    S, big, small = 0.005, 1.0, 1e-5
    assert np.isclose(series(S, big), S, rtol=1e-2)     # C>>S -> S
    assert np.isclose(series(S, small), small, rtol=1e-2)  # C<<S -> C
    assert series(S, 0.01) <= min(S, 0.01) + 1e-15      # never exceeds either
    assert np.isclose(series(0.0, 0.01), 0.0)           # dead pump -> 0


def test_effective_speed_throttled_by_tube():
    sys = SystemConfig.from_yaml(os.path.join(CFG_DIR, "chamber_with_tube.yaml"))
    # In the molecular regime, tube conductance is a few L/s < 5 L/s pump,
    # so S_eff is noticeably below the pump speed.
    P = 1e-3  # Pa, deep molecular
    S_eff = physics.effective_speed(P, sys)
    S_pump = physics.pump_speed(P, sys)
    C = tube_conductance(P, sys.tube, sys.gas)
    assert S_eff < S_pump
    assert np.isclose(S_eff, series(S_pump, C))


def test_tube_slows_pumpdown_and_conserves():
    sys_t = SystemConfig.from_yaml(os.path.join(CFG_DIR, "chamber_with_tube.yaml"))
    # Same system, tube removed.
    sys_n = SystemConfig(V=sys_t.V, S=sys_t.S, P0=sys_t.P0, P_ult=sys_t.P_ult,
                         Q_leak=sys_t.Q_leak, outgassing=sys_t.outgassing)
    t_end = 300.0
    t, P_t = run_pumpdown(sys_t, t_end, n_points=800)
    _, P_n = run_pumpdown(sys_n, t_end, n_points=800)
    # Throttled system is at higher pressure at a fixed early time.
    i = int(np.argmin(np.abs(t - 30.0)))
    assert P_t[i] > P_n[i]

    # Conservation with a (pressure-dependent) S_eff.
    S_eff = physics.effective_speed(P_t, sys_t)
    Q_pump = S_eff * (P_t - sys_t.P_ult)
    Q_src = sys_t.Q_leak + sys_t.outgassing.throughput(t)
    lhs = np.trapezoid(Q_pump, t)
    rhs = sys_t.V * (P_t[0] - P_t[-1]) + np.trapezoid(Q_src, t)
    assert np.isclose(lhs, rhs, rtol=1e-3)


def test_fat_tube_recovers_no_tube():
    base = dict(V=0.05, S=0.005, P0=1e5, P_ult=1.0)
    sys_n = SystemConfig(**base)
    sys_fat = SystemConfig(tube=Tube(d=0.5, L=0.05), gas=AIR_20C, **base)  # huge
    t, P_n = run_pumpdown(sys_n, 60.0, n_points=300)
    _, P_f = run_pumpdown(sys_fat, 60.0, n_points=300)
    rel = np.abs(P_f - P_n) / np.maximum(P_n, 1e-30)
    assert rel.max() < 1e-3


def test_no_tube_speed_equals_pump():
    sys = SystemConfig(V=0.05, S=0.005, P0=1e5)
    for P in (1e5, 1e0, 1e-4):
        assert physics.effective_speed(P, sys) == physics.pump_speed(P, sys)
