"""Gap 3: conductance regime switching. DEFAULT = Knudsen additive form.

  1. High P -> pump-limited (S_eff ~ S_pump); low P -> conductance-limited
     (S_eff ~ C_molecular).
  2. The default (Knudsen) has only the SHALLOW, physical Knudsen minimum near
     Kn~1 (dip < 7%, beta bounded > -0.05). The interpolating blend has a
     spurious deep dip (~20%) and large negative beta (< -0.15). Preserved as a
     regression check: the "beta goes negative" tell must stay SMALL (real
     minimum) and never grow back to the blend's exaggerated value.
  3. Aperture correction is negligible at L/d = 100 (long-tube regime).
  4. Default (Knudsen additive) vs interpolating blend differ by ~45% in the
     transition (Kn ~ 0.1) -- documented so it can't silently drift.
  5. Gap-2 loop: in a tube-limited (beta != 0) run, the measured tail slope
     matches -alpha*f_out/(1+beta), and the simple -alpha*f_out is wrong.
"""

import os

import numpy as np

from vacsim import SystemConfig, run_pumpdown, units
from vacsim import physics, analysis, diagnostics as dg
from vacsim import conductance as cd
from vacsim.conductance import Tube
from vacsim.gas import AIR_20C
from vacsim.sources import Outgassing

CFG = os.path.join(os.path.dirname(__file__), "..", "examples", "configs")
sysT = SystemConfig.from_yaml(os.path.join(CFG, "long_narrow_tube.yaml"))
tube, gas = sysT.tube, sysT.gas


def test_pump_limited_high_p_conductance_limited_low_p():
    S_pump = sysT.S
    S_hi = physics.effective_speed(units.mbar_to_pa(1000.0), sysT)
    assert np.isclose(S_hi, S_pump, rtol=0.02)               # pump-limited
    C_lo = cd.tube_conductance(units.mbar_to_pa(1e-4), tube, gas)
    S_lo = physics.effective_speed(units.mbar_to_pa(1e-4), sysT)
    assert np.isclose(S_lo, C_lo, rtol=0.05)                 # conductance-limited
    assert S_lo < 0.05 * S_pump                              # tube dominates


def _dip_and_min_beta(cond_fn):
    Ps = np.logspace(np.log10(units.mbar_to_pa(10)),
                     np.log10(units.mbar_to_pa(1e-4)), 2000)
    C = np.array([cond_fn(P, tube, gas) for P in Ps])
    Cmol = cd.molecular_conductance_long(tube, gas)
    i = int(np.argmin(C))
    dip = 1 - C[i] / Cmol
    Kn_min = cd.knudsen(Ps[i], tube, gas)
    # beta of S_eff = series(S_pump, C)
    beta = np.gradient(np.log(cd.series(sysT.S, C)), np.log(Ps))
    return dip, Kn_min, beta.min()


def test_default_has_only_shallow_physical_knudsen_minimum():
    dip, Kn_min, beta_min = _dip_and_min_beta(cd.tube_conductance)
    # Real Knudsen minimum: shallow, near Kn ~ 1.
    assert dip < 0.07, dip                                   # < 7% (measured ~4.7%)
    assert 0.4 < Kn_min < 4.0, Kn_min                        # located near Kn~1
    assert beta_min > -0.05, beta_min                        # only a small dip


def test_blend_has_exaggerated_spurious_dip():
    """Regression: the interpolating blend's artifact stays as bad as we found
    it (deep dip, large negative beta) -- documents WHY it is not the default."""
    dip, Kn_min, beta_min = _dip_and_min_beta(cd.blend_conductance)
    assert dip > 0.15                                        # ~20% deep dip
    assert beta_min < -0.15                                  # large negative beta
    # and it is ~4x deeper than the physical minimum
    dip_def, _, _ = _dip_and_min_beta(cd.tube_conductance)
    assert dip > 3 * dip_def


def test_aperture_correction_negligible_at_long_L_over_d():
    C_long = cd.molecular_conductance_long(tube, gas)
    C_full = cd.molecular_conductance(tube, gas)
    assert C_full < C_long
    assert 0.005 < (1 - C_full / C_long) < 0.03              # ~1.3% at L/d=100


def test_default_vs_blend_transition_gap_is_45pct():
    """The interpolation-vs-addition finding, preserved as a regression check."""
    Ps = np.logspace(np.log10(units.mbar_to_pa(1e2)),
                     np.log10(units.mbar_to_pa(1e-4)), 400)
    C_default = cd.tube_conductance(Ps, tube, gas)            # Knudsen additive
    C_blend = cd.blend_conductance(Ps, tube, gas)             # interpolation
    rel = np.abs(C_blend - C_default) / C_default
    assert 0.30 < rel.max() < 0.60                            # ~45.5% worst
    Kn_worst = cd.knudsen(Ps[np.argmax(rel)], tube, gas)
    assert 0.03 < Kn_worst < 0.3                              # early transition


def test_gap2_loop_tube_limited_tail():
    outg = Outgassing(q_ref=units.outgas_rate_to_si(5e-5),
                      area=units.cm2_to_m2(10000.0), alpha=1.0)
    f = 0.85
    t_ref = 3600.0
    Q_leak = outg.throughput(t_ref) * (1 - f) / f
    sys = SystemConfig(V=0.05, P0=1e5, P_ult=units.mbar_to_pa(1e-6),
                       Q_leak=Q_leak, outgassing=outg, S=10 * units.M3_PER_L,
                       tube=Tube(0.010, 1.000), gas=AIR_20C)
    t, P = run_pumpdown(sys, 2 * t_ref, n_points=6000, rtol=1e-6)
    i = int(np.argmin(np.abs(t - t_ref)))
    b = analysis.breakdown(sys, t, P)
    f_out = b["outgassing"][i] / b["total_source"][i]
    beta = analysis.speed_log_sensitivity(sys, P[i])
    slope = dg.loglog_slope(t, P)[i]

    assert beta > 0.5                                        # tube-driven
    corrected = analysis.predicted_tail_slope(1.0, f_out, beta)
    simple = analysis.predicted_tail_slope(1.0, f_out, 0.0)
    assert abs(slope - corrected) < 2e-2                     # loop closes
    assert abs(slope - simple) > 0.2                         # simple is wrong
