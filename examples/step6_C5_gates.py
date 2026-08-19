"""Step 6 C5: the validity gates firing in the three Gap-2 breakdown regimes.

For each regime, show what classify() returns WITH the gate vs what the raw
slope->f_out mapping WOULD have said without it. A false confident answer in any
of these is the worst failure mode, so we want to see the gate fire.

Run:  python3 -m examples.step6_C5_gates
"""

import numpy as np

from vacsim import SystemConfig, run_pumpdown, units
from vacsim import diagnostics as dg
from vacsim.sources import Outgassing
from vacsim.conductance import Tube
from vacsim.gas import AIR_20C

V, S, T_REF = 0.05, 0.05, 3600.0
_outg = Outgassing(units.outgas_rate_to_si(3e-8), units.cm2_to_m2(8000.0), 1.0)


def ungated_regime(f_out):
    if f_out < dg._LEAK_CUT:
        return "leak-limited"
    if f_out > dg._OUTGAS_CUT:
        return "outgassing-limited"
    return "mixed"


# ---- Gate 1: near P_ult (pump floor, NOT a leak) ----
print("=== Gate 1: near P_ult (pump at its ultimate, no leak, no outgassing) ===")
sysU = SystemConfig(V=V, S=S, P0=1e5, P_ult=units.mbar_to_pa(1e-3))
t, P = run_pumpdown(sysU, 200 * (V / S), n_points=6000)   # settle onto P_ult
r_told = dg.classify(t, P, V=V, S_eff=S, alpha=1.0, P_ult=units.mbar_to_pa(1e-3))
r_blind = dg.classify(t, P, V=V, S_eff=S, alpha=1.0)      # P_ult not supplied
print(f"  told P_ult  : {r_told.regime}  (conf {r_told.confidence})")
print(f"  NOT told    : {r_blind.regime}  (conf {r_blind.confidence})  <- "
      f"calls the pump floor a LEAK")
print("  -> shape alone cannot tell 'at ultimate' from 'leak'; only the P_ult "
     "input fires the gate.")

# ---- Gate 2: t not >> tau (sampled during the dive) ----
print("\n=== Gate 2: sampled during the dive (t not >> tau) ===")
sysO = SystemConfig(V=V, S=S, P0=1e5, P_ult=units.mbar_to_pa(1e-9), outgassing=_outg)
t, P = run_pumpdown(sysO, 3.0, n_points=60)               # tau=1s, only 3 tau
r = dg.classify(t, P, V=V, S_eff=S, alpha=1.0)
print(f"  returns     : {r.regime}  (conf {r.confidence}, valid={r.valid})")
print(f"  raw slope   : {r.slope:+.2f} -> f_out={r.f_out:.2f} -> would say "
      f"'{ungated_regime(r.f_out)}' (a still-diving curve mis-read)")

# ---- Gate 3: mixed range, beta unknown ----
print("\n=== Gate 3: mixed range with beta unknown (tube-limited) ===")
outg_h = Outgassing(units.outgas_rate_to_si(5e-5), units.cm2_to_m2(10000.0), 1.0)
sysM = SystemConfig(V=0.05, P0=1e5, P_ult=units.mbar_to_pa(1e-6),
                    Q_leak=outg_h.throughput(T_REF) * 0.4 / 0.6,   # f_out~0.6
                    outgassing=outg_h, S=10 * units.M3_PER_L,
                    tube=Tube(0.010, 1.000), gas=AIR_20C)
t, P = run_pumpdown(sysM, 2 * T_REF, n_points=6000, rtol=1e-6)
r0 = dg.classify(t, P, V=sysM.V, S_eff=10 * units.M3_PER_L, alpha=1.0)  # beta=0
rm = dg.classify_system(sysM, t, P)                                    # beta known
print(f"  beta assumed 0 : {r0.regime}  (conf {r0.confidence})  f_out={r0.f_out:.2f}")
print(f"  beta from model: {rm.regime}  (conf {rm.confidence})  f_out={rm.f_out:.2f}")
print("  NOTE: this is LOW CONFIDENCE, not 'insufficient data' -- the CURVE is")
print("  fine; the missing thing is an INPUT (beta). Supplying it resolves the")
print("  split. That is a different failure than gates 1-2 (missing data).")

# ---- The P_ult vs leak degeneracy (belongs with C3.2) ----
print("\n=== Degeneracy: pump-ultimate floor vs leak floor are identical in shape ===")
floor = units.mbar_to_pa(1e-3)
sys_ult = SystemConfig(V=V, S=S, P0=1e5, P_ult=floor)                     # at ultimate
sys_leak = SystemConfig(V=V, S=S, P0=1e5, P_ult=units.mbar_to_pa(1e-9),
                        Q_leak=floor * S)                                 # leak floor
tu, Pu = run_pumpdown(sys_ult, 200 * (V / S), n_points=4000)
tl, Pl = run_pumpdown(sys_leak, 200 * (V / S), n_points=4000)
su = dg.classify(tu, Pu, V=V, S_eff=S).slope
sl = dg.classify(tl, Pl, V=V, S_eff=S).slope
print(f"  ultimate-floor slope = {su:+.4f} ; leak-floor slope = {sl:+.4f}")
print(f"  identical flat shape (both ~0) -> UNRESOLVABLE from the curve; only an")
print(f"  independent P_ult, or a rate-of-rise test, distinguishes them.")
