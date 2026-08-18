"""Step 1 verification tests.

We check the simulator against things we KNOW must be true, not just that the
code executes:

  1. Analytic solution:   P(t) = P0 * exp(-(S/V) t)   for constant S, no
     sources, perfect pump. This is the whole point of step 1.
  2. Time constant:       after t = tau = V/S, pressure has fallen to P0/e.
  3. Gas-balance / conservation: the integral of gas removed by the pump over
     [0, t_end] must equal the gas the chamber lost, V*(P0 - P(t_end)).
     (No sources, so every molecule that left the chamber went through the pump.)
  4. Unit round-trips: the mbar/L boundary layer is its own inverse.
  5. Limiting case: S -> 0 means no pumping, pressure must stay at P0.
"""

import numpy as np

from vacsim import SystemConfig, run_pumpdown
from vacsim import units, physics


def _P_analytic(t, sys):
    return sys.P0 * np.exp(-(sys.S / sys.V) * t)


def test_matches_analytic_exponential():
    # A 50 L chamber pumped at 5 L/s from 1000 mbar. tau = V/S = 0.05/0.005 = 10 s.
    sys = SystemConfig.from_user_config(
        {"volume_L": 50.0, "pump_speed_Lps": 5.0, "P0_mbar": 1000.0}
    )
    t, P = run_pumpdown(sys, t_end=10 * sys.tau, n_points=500)
    P_exact = _P_analytic(t, sys)

    # Relative error, guarded against the tiny tail values.
    rel_err = np.abs(P - P_exact) / np.maximum(P_exact, 1e-30)
    assert rel_err.max() < 1e-6, f"max rel err {rel_err.max():.2e}"


def test_one_time_constant_is_P0_over_e():
    sys = SystemConfig.from_user_config(
        {"volume_L": 50.0, "pump_speed_Lps": 5.0, "P0_mbar": 1000.0}
    )
    t, P = run_pumpdown(sys, t_end=sys.tau, n_points=200)
    # Last sample is exactly t = tau.
    assert np.isclose(t[-1], sys.tau)
    assert np.isclose(P[-1], sys.P0 / np.e, rtol=1e-6)


def test_gas_conservation():
    """Gas removed by pump == gas lost by chamber. No sources here."""
    sys = SystemConfig.from_user_config(
        {"volume_L": 50.0, "pump_speed_Lps": 5.0, "P0_mbar": 1000.0}
    )
    t, P = run_pumpdown(sys, t_end=8 * sys.tau, n_points=4000)

    # Throughput pumped = S*(P - P_ult); integrate over time -> gas removed.
    Q_pumped = sys.S * (P - sys.P_ult)                 # Pa*m^3/s
    gas_removed = np.trapezoid(Q_pumped, t)            # Pa*m^3
    gas_lost_by_chamber = sys.V * (P[0] - P[-1])       # Pa*m^3

    assert np.isclose(gas_removed, gas_lost_by_chamber, rtol=1e-4)


def test_zero_speed_holds_pressure():
    """Limiting case S->0: nothing pumps, pressure must not move."""
    sys = SystemConfig(V=0.05, S=0.0, P0=1.0e5)
    t, P = run_pumpdown(sys, t_end=100.0, n_points=50)
    assert np.allclose(P, sys.P0, rtol=1e-10)


def test_unit_roundtrips():
    for p in (1e-6, 1.0, 1013.25):
        assert np.isclose(units.pa_to_mbar(units.mbar_to_pa(p)), p)
    for v in (0.5, 50.0, 1e4):
        assert np.isclose(units.m3_to_l(units.l_to_m3(v)), v)
    for q in (1e-9, 1.0, 500.0):
        assert np.isclose(units.pam3s_to_mbarls(units.mbarls_to_pam3s(q)), q)


def test_dpdt_sign_and_floor():
    """RHS sanity: pumping drives P down toward P_ult, and stops at P_ult."""
    sys = SystemConfig(V=0.05, S=0.005, P0=1.0e5, P_ult=1.0e-2)
    assert physics.dPdt(0.0, 1.0e5, sys) < 0.0          # pumping down
    assert np.isclose(physics.dPdt(0.0, sys.P_ult, sys), 0.0)  # at floor, no change
