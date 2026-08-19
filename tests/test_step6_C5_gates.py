"""Step 6 C5: the validity gates fire in the three Gap-2 breakdown regimes,
and the pump-ultimate-vs-leak shape degeneracy.
"""

import numpy as np

from vacsim import SystemConfig, run_pumpdown, units
from vacsim import diagnostics as dg
from vacsim.sources import Outgassing
from vacsim.conductance import Tube
from vacsim.gas import AIR_20C

V, S, T_REF = 0.05, 0.05, 3600.0
_outg = Outgassing(units.outgas_rate_to_si(3e-8), units.cm2_to_m2(8000.0), 1.0)


def test_gate_near_pult_fires_and_would_falsely_read_leak():
    sys = SystemConfig(V=V, S=S, P0=1e5, P_ult=units.mbar_to_pa(1e-3))
    t, P = run_pumpdown(sys, 200 * (V / S), n_points=6000)
    told = dg.classify(t, P, V=V, S_eff=S, P_ult=units.mbar_to_pa(1e-3))
    blind = dg.classify(t, P, V=V, S_eff=S)                # P_ult not supplied
    assert told.regime == "insufficient data"             # gate fires
    assert blind.regime == "leak-limited" and blind.confidence == "high"  # the trap


def test_gate_too_early_fires():
    sys = SystemConfig(V=V, S=S, P0=1e5, P_ult=units.mbar_to_pa(1e-9),
                       outgassing=_outg)
    t, P = run_pumpdown(sys, 3.0, n_points=60)             # only ~3 tau
    r = dg.classify(t, P, V=V, S_eff=S)
    assert r.regime == "insufficient data" and not r.valid


def test_gate_mixed_beta_unknown_is_low_confidence_not_insufficient():
    outg_h = Outgassing(units.outgas_rate_to_si(5e-5), units.cm2_to_m2(10000.0), 1.0)
    sys = SystemConfig(V=0.05, P0=1e5, P_ult=units.mbar_to_pa(1e-6),
                       Q_leak=outg_h.throughput(T_REF) * 0.4 / 0.6,
                       outgassing=outg_h, S=10 * units.M3_PER_L,
                       tube=Tube(0.010, 1.000), gas=AIR_20C)
    t, P = run_pumpdown(sys, 2 * T_REF, n_points=6000, rtol=1e-6)
    r0 = dg.classify(t, P, V=sys.V, S_eff=10 * units.M3_PER_L)   # beta=0
    rm = dg.classify_system(sys, t, P)                          # beta known
    assert r0.valid and r0.confidence == "low"            # not "insufficient"
    assert rm.confidence == "high"                        # input resolves it


def test_pult_vs_leak_floor_shape_degeneracy():
    floor = units.mbar_to_pa(1e-3)
    su = dg.classify(*run_pumpdown(SystemConfig(V=V, S=S, P0=1e5, P_ult=floor),
                                   200 * (V / S), n_points=4000),
                     V=V, S_eff=S).slope
    sl = dg.classify(*run_pumpdown(SystemConfig(V=V, S=S, P0=1e5,
                                   P_ult=units.mbar_to_pa(1e-9), Q_leak=floor * S),
                                   200 * (V / S), n_points=4000),
                     V=V, S_eff=S).slope
    assert abs(su) < 1e-3 and abs(sl) < 1e-3              # both flat, identical
    assert abs(su - sl) < 1e-3                            # unresolvable from shape
