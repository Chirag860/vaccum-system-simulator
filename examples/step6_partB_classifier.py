"""Step 6, Part B: the leak/outgassing classifier.

Runs the classifier on the two known Part-A signatures, then quantifies the two
honesty costs the classifier must own up to: assuming beta=0 on a tube-limited
system, and assuming the wrong alpha.

Run:  python3 -m examples.step6_partB_classifier
"""

import numpy as np

from vacsim import SystemConfig, run_pumpdown, units
from vacsim import diagnostics as dg, analysis
from vacsim.conductance import Tube
from vacsim.gas import AIR_20C
from vacsim.sources import Outgassing

V, S, P_ult = 0.05, 0.05, units.mbar_to_pa(1e-9)
T_REF = 3600.0
outg_metal = Outgassing(q_ref=units.outgas_rate_to_si(3e-8),
                        area=units.cm2_to_m2(8000.0), alpha=1.0)
Q_out_1h = outg_metal.throughput(T_REF)

# --- the two known signatures (same as Part A) ---
sys_leak = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ult, Q_leak=Q_out_1h)
sys_outg = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ult, outgassing=outg_metal)

print("=== classifier on the two known signatures (curve + V + S_eff) ===")
for name, sys in (("pure leak", sys_leak), ("pure outgassing", sys_outg)):
    t, P = run_pumpdown(sys, 2 * T_REF, n_points=3000)
    # curve-only user: knows V and S_eff, assumes alpha=1, does NOT know beta
    res = dg.classify(t, P, V=sys.V, S_eff=S, alpha=1.0, P_ult=sys.P_ult)
    print(f"\n[{name}]")
    print(res.report())

# --- beta=0 cost on a tube-limited outgassing system (Gap 3 config) ---
print("\n\n=== cost of assuming beta=0 (tube-limited, pure outgassing) ===")
outg_heavy = Outgassing(q_ref=units.outgas_rate_to_si(5e-5),
                        area=units.cm2_to_m2(10000.0), alpha=1.0)
sysE = SystemConfig(V=0.05, P0=1e5, P_ult=units.mbar_to_pa(1e-6),
                    outgassing=outg_heavy, S=10 * units.M3_PER_L,
                    tube=Tube(0.010, 1.000), gas=AIR_20C)
t, P = run_pumpdown(sysE, 2 * T_REF, n_points=6000, rtol=1e-6)
i = int(np.argmin(np.abs(t - T_REF)))
beta_true = analysis.speed_log_sensitivity(sysE, P[i])
S_eff_true = float(__import__("vacsim").physics.effective_speed(P[i], sysE))

res_assume0 = dg.classify(t, P, V=sysE.V, S_eff=S_eff_true, alpha=1.0)
res_model = dg.classify_system(sysE, t, P)
print(f"true beta at tail = {beta_true:.3f}  (pure outgassing, f_out_true = 1.0)")
print(f"  assuming beta=0     -> f_out={res_assume0.f_out:.2f}  [{res_assume0.regime}]  "
      f"conf={res_assume0.confidence}")
print(f"  beta from model     -> f_out={res_model.f_out:.2f}  [{res_model.regime}]  "
      f"conf={res_model.confidence}")
print(f"  predicted 1/(1+beta) = {1/(1+beta_true):.2f}  "
      f"(confirms: beta=0 misreads pure outgassing as ~half leak)")

# --- alpha cost: assume metal on a real elastomer ---
print("\n=== cost of assuming the wrong alpha (elastomer read as metal) ===")
outg_elast = Outgassing(q_ref=units.outgas_rate_to_si(3e-7),
                        area=units.cm2_to_m2(2000.0), alpha=0.5)
sysEl = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ult, outgassing=outg_elast)
t, P = run_pumpdown(sysEl, 2 * T_REF, n_points=3000)
r_metal = dg.classify(t, P, V=V, S_eff=S, alpha=1.0)   # wrong alpha
r_elast = dg.classify(t, P, V=V, S_eff=S, alpha=0.5)   # correct alpha
print(f"true alpha=0.5 (elastomer), pure outgassing (f_out_true=1.0):")
print(f"  assume alpha=1.0 -> f_out={r_metal.f_out:.2f}  [{r_metal.regime}]  (misread)")
print(f"  assume alpha=0.5 -> f_out={r_elast.f_out:.2f}  [{r_elast.regime}]  (correct)")
print(f"  scaling alpha_true/alpha_assumed = {0.5/1.0:.2f} confirms the halving")
