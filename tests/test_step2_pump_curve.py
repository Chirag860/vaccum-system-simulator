"""Step 2 verification: ultimate pressure + S(P) curve.

Checks against things that must be true:

  1. Analytic with P_ult (constant S):
        P(t) = P_ult + (P0 - P_ult) exp(-S t/V)
  2. Pressure asymptotes to P_ult, never below it.
  3. Gas conservation with P_ult in the pumping term.
  4. PumpCurve: interpolates in log10(P), reproduces datasheet points exactly,
     clamps outside the range, and reduces to constant for a flat curve.
  5. Not-double-counting sanity: with a flat S_vol curve, the sim equals the
     constant-S analytic solution (proves the curve path and the scalar path
     agree, and that P_ult is applied once).
  6. YAML round-trip: from_yaml gives the same SI object as from_user_config.
"""

import os

import numpy as np

from vacsim import SystemConfig, run_pumpdown
from vacsim.pump import PumpCurve
from vacsim import units

CFG_DIR = os.path.join(os.path.dirname(__file__), "..", "examples", "configs")


def _P_analytic_ult(t, sys):
    return sys.P_ult + (sys.P0 - sys.P_ult) * np.exp(-(sys.S / sys.V) * t)


def test_analytic_with_ultimate_pressure():
    sys = SystemConfig(V=0.05, S=0.005, P0=1.0e5, P_ult=1.0)  # P_ult = 1 Pa
    t, P = run_pumpdown(sys, t_end=10 * sys.tau, n_points=600)
    exact = _P_analytic_ult(t, sys)
    rel = np.abs(P - exact) / np.maximum(exact, 1e-30)
    assert rel.max() < 1e-6, f"max rel err {rel.max():.2e}"


def test_asymptotes_to_ult_and_never_below():
    sys = SystemConfig(V=0.05, S=0.005, P0=1.0e5, P_ult=1.0)
    t, P = run_pumpdown(sys, t_end=20 * sys.tau, n_points=400)
    assert np.all(P >= sys.P_ult - 1e-9)              # never undershoot floor
    assert np.isclose(P[-1], sys.P_ult, rtol=1e-3)    # settles onto floor


def test_gas_conservation_with_ult():
    sys = SystemConfig(V=0.05, S=0.005, P0=1.0e5, P_ult=1.0)
    t, P = run_pumpdown(sys, t_end=8 * sys.tau, n_points=4000)
    Q_pumped = sys.S * (P - sys.P_ult)
    assert np.isclose(np.trapezoid(Q_pumped, t),
                      sys.V * (P[0] - P[-1]), rtol=1e-4)


def test_curve_hits_datasheet_points_in_logP():
    # Points in SI. Speed varies so interpolation is actually exercised.
    P_pts = [units.mbar_to_pa(p) for p in (1000, 10, 0.1)]
    S_pts = [units.lps_to_m3ps(s) for s in (4.0, 5.0, 3.0)]
    c = PumpCurve(P_pts, S_pts)
    for P, S in zip(P_pts, S_pts):
        assert np.isclose(c.speed(P), S)
    # Midpoint in log10(P) between 1000 and 10 mbar is sqrt(1000*10)=100 mbar;
    # linear-in-logP interp => halfway in speed between 4.0 and 5.0 = 4.5 L/s.
    P_mid = units.mbar_to_pa(100.0)
    assert np.isclose(c.speed(P_mid), units.lps_to_m3ps(4.5))


def test_curve_clamps_outside_range():
    c = PumpCurve([units.mbar_to_pa(100), units.mbar_to_pa(0.1)],
                  [units.lps_to_m3ps(5.0), units.lps_to_m3ps(3.0)])
    assert np.isclose(c.speed(units.mbar_to_pa(1e5)),
                      units.lps_to_m3ps(5.0))   # above range -> top point
    assert np.isclose(c.speed(units.mbar_to_pa(1e-6)),
                      units.lps_to_m3ps(3.0))   # below range -> bottom point


def test_flat_curve_matches_constant_analytic():
    """Flat S_vol curve must give the same answer as scalar S -> proves the
    curve path is consistent and P_ult is not double-applied."""
    S = 0.005
    sys_c = SystemConfig(V=0.05, P0=1.0e5, P_ult=1.0,
                         pump_curve=PumpCurve.constant(S))
    t, P = run_pumpdown(sys_c, t_end=8 * (0.05 / S), n_points=500)
    exact = 1.0 + (1.0e5 - 1.0) * np.exp(-(S / 0.05) * t)
    rel = np.abs(P - exact) / np.maximum(exact, 1e-30)
    assert rel.max() < 1e-6


def test_yaml_matches_dict():
    path = os.path.join(CFG_DIR, "rotary_curve.yaml")
    from_yaml = SystemConfig.from_yaml(path)
    cfg = {
        "volume_L": 50.0, "P0_mbar": 1000.0, "P_ult_mbar": 1.0e-2,
        "speed_curve": [[1013.0, 4.2], [100.0, 5.0], [10.0, 5.0],
                        [1.0, 5.0], [0.1, 4.9], [0.03, 4.5]],
    }
    from_dict = SystemConfig.from_user_config(cfg)
    assert np.isclose(from_yaml.V, from_dict.V)
    assert np.isclose(from_yaml.P0, from_dict.P0)
    assert np.isclose(from_yaml.P_ult, from_dict.P_ult)
    # curves agree at a probe pressure
    Pp = units.mbar_to_pa(50.0)
    assert np.isclose(from_yaml.pump_curve.speed(Pp),
                      from_dict.pump_curve.speed(Pp))


def test_exactly_one_pump_spec_required():
    import pytest
    with pytest.raises(ValueError):
        SystemConfig(V=0.05, P0=1e5)                       # neither
    with pytest.raises(ValueError):
        SystemConfig(V=0.05, P0=1e5, S=0.005,
                     pump_curve=PumpCurve.constant(0.005))  # both
