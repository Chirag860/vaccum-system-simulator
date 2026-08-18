"""Step 3 verification: leaks, outgassing, conservation, and stiffness.

Physical checks:
  1. Leak-only has a closed form:  P -> P_ult + Q_leak/S (a hard floor), with
     P(t) = P_inf + (P0 - P_inf) exp(-S t/V). Analytic test.
  2. Steady-state balance: at the leak floor, pumping throughput == leak.
  3. Outgassing quasi-static tail: when V/S << t and outgassing dominates,
     P(t) ~ P_ult + Q_outgas(t)/S. The full integration must approach it.
  4. Gas conservation WITH sources:
        integral(Q_pump) = V*(P0 - P_end) + integral(Q_source)
  5. Outgassing power law: throughput halves-per-decade behaviour and units.
  6. Numerics: log-space vs linear-space agree; and LSODA is dramatically
     cheaper than RK45 on the stiff plateau (the stiffness claim, measured).
  7. Term breakdown sums to the net RHS.
"""

import os

import numpy as np

from vacsim import SystemConfig, run_pumpdown, integrate_pumpdown
from vacsim import units, physics
from vacsim.sources import Outgassing

CFG_DIR = os.path.join(os.path.dirname(__file__), "..", "examples", "configs")


def test_leak_only_analytic_floor():
    # constant S, a leak, no outgassing.
    Q_leak = units.mbarls_to_pam3s(5e-5)
    sys = SystemConfig(V=0.05, S=0.005, P0=1.0e5, P_ult=1.0, Q_leak=Q_leak)
    P_inf = sys.P_ult + Q_leak / sys.S            # predicted floor [Pa]
    t, P = run_pumpdown(sys, t_end=20 * sys.tau, n_points=600)
    exact = P_inf + (sys.P0 - P_inf) * np.exp(-(sys.S / sys.V) * t)
    rel = np.abs(P - exact) / np.maximum(exact, 1e-30)
    assert rel.max() < 1e-5
    assert np.isclose(P[-1], P_inf, rtol=1e-3)    # settles onto leak floor


def test_leak_floor_balance():
    Q_leak = units.mbarls_to_pam3s(5e-5)
    sys = SystemConfig(V=0.05, S=0.005, P0=1.0e5, P_ult=1.0, Q_leak=Q_leak)
    t, P = run_pumpdown(sys, t_end=30 * sys.tau, n_points=200)
    # At the floor, pumping removal must equal the leak supply.
    pump_out = sys.S * (P[-1] - sys.P_ult)
    assert np.isclose(pump_out, Q_leak, rtol=1e-3)


def test_outgassing_quasistatic_tail():
    # Outgassing only. Fast pump so V/S is small vs the tail times we probe.
    outg = Outgassing(q_ref=units.outgas_rate_to_si(3e-8),
                      area=units.cm2_to_m2(8000.0), alpha=1.0)
    sys = SystemConfig(V=0.05, S=0.02, P0=1.0e3, P_ult=1e-4, outgassing=outg)
    tau = sys.V / sys.S
    t, P = run_pumpdown(sys, t_end=3600.0, n_points=500)
    # Quasi-static prediction P ~ P_ult + Q_out(t)/S, valid where t >> tau.
    mask = t > 50 * tau
    Q_out = outg.throughput(t[mask])
    P_qs = sys.P_ult + Q_out / sys.S
    rel = np.abs(P[mask] - P_qs) / P_qs
    assert rel.max() < 0.05, f"quasi-static mismatch {rel.max():.3f}"


def test_gas_conservation_with_sources():
    sys = SystemConfig.from_yaml(os.path.join(CFG_DIR, "chamber_metal.yaml"))
    t, P = run_pumpdown(sys, t_end=2000.0, n_points=6000)
    Q_pump = sys.S * (P - sys.P_ult)
    Q_src = sys.Q_leak + sys.outgassing.throughput(t)
    lhs = np.trapezoid(Q_pump, t)
    rhs = sys.V * (P[0] - P[-1]) + np.trapezoid(Q_src, t)
    assert np.isclose(lhs, rhs, rtol=1e-3)


def test_outgassing_powerlaw_units():
    # alpha=1: throughput at 2h is half that at 1h.
    outg = Outgassing(q_ref=units.outgas_rate_to_si(1e-8),
                      area=units.cm2_to_m2(1000.0), alpha=1.0)
    q1 = outg.throughput(3600.0)
    q2 = outg.throughput(7200.0)
    assert np.isclose(q2, q1 / 2, rtol=1e-12)
    # Value at t_ref equals q_ref * area (ratio = 1).
    expected = units.outgas_rate_to_si(1e-8) * units.cm2_to_m2(1000.0)
    assert np.isclose(q1, expected, rtol=1e-12)
    # alpha=0.5 (elastomer): 4x time -> half throughput.
    e = Outgassing(q_ref=1.0, area=1.0, alpha=0.5)
    assert np.isclose(e.throughput(4 * 3600.0), e.throughput(3600.0) / 2)


def test_tfloor_guards_divergence():
    outg = Outgassing(q_ref=1.0, area=1.0, alpha=1.0, t_floor=1.0)
    # Below t_floor the value is held finite (== value at t_floor).
    assert np.isfinite(outg.throughput(0.0))
    assert outg.throughput(0.0) == outg.throughput(1.0)


def test_log_and_linear_space_agree():
    sys = SystemConfig.from_yaml(os.path.join(CFG_DIR, "chamber_metal.yaml"))
    t_lin, P_lin = run_pumpdown(sys, 2000.0, n_points=400, space="linear")
    t_log, P_log = run_pumpdown(sys, 2000.0, n_points=400, space="log")
    rel = np.abs(P_lin - P_log) / np.maximum(P_log, 1e-30)
    assert rel.max() < 1e-4


def test_lsoda_cheaper_than_rk45_on_stiff_plateau():
    """The stiffness claim, measured. Stiffness ratio ~ S*t_end/V: here a fast
    pump (tau = V/S = 0.1 s) held over an hour makes it ~3.6e4. An explicit
    method (RK45) is stability-limited to steps ~2.8*tau and pays a huge
    step-count penalty; LSODA goes implicit and takes big steps. Same answer."""
    from vacsim.sources import Outgassing
    outg = Outgassing(q_ref=units.outgas_rate_to_si(3e-8),
                      area=units.cm2_to_m2(8000.0), alpha=1.0)
    stiff = SystemConfig(V=0.01, S=0.1, P0=1.0e5, P_ult=1e-4, outgassing=outg)
    t_end = 3600.0  # tau = 0.1 s, so t_end/tau = 3.6e4 -> genuinely stiff
    _, P_lsoda, sol_l = integrate_pumpdown(stiff, t_end, n_points=50,
                                           method="LSODA", space="log")
    _, P_rk45, sol_r = integrate_pumpdown(stiff, t_end, n_points=50,
                                          method="RK45", space="log")
    assert np.isclose(P_lsoda[-1], P_rk45[-1], rtol=1e-3)   # same physics
    assert sol_r.nfev > 5 * sol_l.nfev, (sol_r.nfev, sol_l.nfev)  # big penalty


def test_terms_sum_to_rhs():
    sys = SystemConfig.from_yaml(os.path.join(CFG_DIR, "chamber_metal.yaml"))
    t, P = 100.0, 5.0e2
    d = physics.terms(t, P, sys)
    net = (-d["pumping"] + d["leak"] + d["outgassing"]) / sys.V
    assert np.isclose(net, physics.dPdt(t, P, sys), rtol=1e-12)
