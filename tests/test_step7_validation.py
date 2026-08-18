"""Step 7 verification: the validation harness itself, and the published
benchmarks it scores.

  1. validate() on a sim-vs-itself reference -> ~0 error (harness sanity).
  2. time_to_pressure() recovers a known analytic crossing time.
  3. Leybold example: tau = V/S = 120 s reproduced; the numerical pipeline
     matches the published closed-form pump-down time to <0.1% over 5 decades;
     time to 0.1 mbar ~ 18.5 min (Leybold headline).
  4. Published physical anchors: molecular C = 12.1 d^3/L, MFP*P ~ 6.6e-3 Pa*m.
"""

import os

import numpy as np

from vacsim import SystemConfig, run_pumpdown, units
from vacsim import validation as val
from vacsim.conductance import Tube, molecular_conductance_long
from vacsim.gas import AIR_20C

CFG = os.path.join(os.path.dirname(__file__), "..", "examples", "configs")


def test_validate_self_consistent_is_near_zero():
    sys = SystemConfig(V=0.05, S=0.005, P0=1e5, P_ult=1.0)
    t, P = run_pumpdown(sys, 8 * sys.tau, n_points=300)
    ref = val.ReferenceData("self", "sim", t, P)
    r = val.validate(sys, ref, n_points=4000)
    assert r.rms_log_err < 1e-4
    assert r.max_log_err < 1e-3


def test_time_to_pressure_matches_analytic():
    sys = SystemConfig(V=0.05, S=0.005, P0=1e5, P_ult=0.0)
    t, P = run_pumpdown(sys, 10 * sys.tau, n_points=5000)
    # analytic: P0 exp(-t/tau) = target -> t = tau ln(P0/target)
    target = 1e3
    t_hit = val.time_to_pressure(t, P, target)
    assert np.isclose(t_hit, sys.tau * np.log(sys.P0 / target), rtol=1e-3)


def test_leybold_tau_and_pipeline_vs_closed_form():
    sys = SystemConfig.from_yaml(os.path.join(CFG, "leybold_example.yaml"))
    assert np.isclose(sys.tau, 120.0, atol=1.0)          # published tau = 120 s

    targets = units.mbar_to_pa(np.array([100.0, 10.0, 1.0, 0.5, 0.1]))
    rep, sim_t, ana_t = val.validate_roughing_time(sys, targets)
    assert rep["max_rel_time_err"] < 1e-3                 # pipeline == published form

    # Headline: time to 0.1 mbar ~ Leybold's 18.5 min.
    t_sim, P_sim = run_pumpdown(sys, 12 * sys.tau, n_points=8000)
    t01 = val.time_to_pressure(t_sim, P_sim, units.mbar_to_pa(0.1))
    assert 17.5 * 60 < t01 < 19.5 * 60                    # 17.5-19.5 min window


def test_published_conductance_and_mfp_anchors():
    # O'Hanlon air molecular conductance: 12.1 * d^3/L [L/s], d,L in cm.
    C = units.m3ps_to_lps(molecular_conductance_long(Tube(0.10, 1.00), AIR_20C))
    assert np.isclose(C, 121.0, rtol=0.02)
    # Standard air mean-free-path * pressure product.
    assert np.isclose(AIR_20C.mean_free_path(1.0) * 1.0, 6.6e-3, rtol=0.05)


def test_reference_from_user_points_units():
    ref = val.ReferenceData.from_user_points(
        "x", "src", t_s=[0, 10, 20], P_mbar=[1000, 100, 10])
    assert np.isclose(ref.P[0], units.mbar_to_pa(1000))
    assert np.isclose(ref.P[-1], units.mbar_to_pa(10))
