"""Step 6 C1: accuracy of the classifier across the whole f_out range.

Tube-limited system (beta != 0 at the tail) so the two beta strategies diverge.
Sweep true outgassing fraction 0..1 by tuning the leak against a fixed heavy
outgassing source. Classify twice: beta computed from the model, and beta
assumed 0. Report true f_out (at the classifier's representative tail time),
both estimates, their errors, and the confidence each returns.

The real question: does the confidence flag track the actual error?

Run:  python3 -m examples.step6_C1_accuracy_sweep
"""

import numpy as np

from vacsim import SystemConfig, run_pumpdown, units, physics
from vacsim import diagnostics as dg, analysis
from vacsim.conductance import Tube
from vacsim.gas import AIR_20C
from vacsim.sources import Outgassing

T_REF = 3600.0
TUBE = Tube(0.010, 1.000)
PUMP = 10 * units.M3_PER_L
P_ULT = units.mbar_to_pa(1e-6)
outg = Outgassing(q_ref=units.outgas_rate_to_si(5e-5),
                  area=units.cm2_to_m2(10000.0), alpha=1.0)
Q_OUT_REF = outg.throughput(T_REF)


def build(f):
    """System whose outgassing fraction at t_ref is f (0=pure leak, 1=pure og)."""
    if f <= 0:
        return SystemConfig(V=0.05, P0=1e5, P_ult=P_ULT, Q_leak=Q_OUT_REF,
                            S=PUMP, tube=TUBE, gas=AIR_20C)
    Q_leak = Q_OUT_REF * (1 - f) / f
    return SystemConfig(V=0.05, P0=1e5, P_ult=P_ULT, Q_leak=Q_leak,
                        outgassing=outg, S=PUMP, tube=TUBE, gas=AIR_20C)


print("tube-limited system: d=10mm x 1m, pump 10 L/s, heavy outgassing")
print(f"{'true f':>7} {'est(model)':>10} {'err':>7} {'conf':>7} | "
      f"{'est(b=0)':>9} {'err':>7} {'conf':>7}")
rows = []
for f in np.linspace(0, 1, 21):
    sys = build(f)
    t, P = run_pumpdown(sys, 2 * T_REF, n_points=6000, rtol=1e-6)
    ok = (t > 0) & (P > 0)
    w = dg._tail_mask(t[ok], P[ok])
    t_rep = float(np.exp(np.mean(np.log(t[ok][w]))))
    Q_out_rep = outg.throughput(t_rep) if sys.outgassing else 0.0
    true_f = Q_out_rep / (Q_out_rep + sys.Q_leak) if (Q_out_rep + sys.Q_leak) else 0.0

    rm = dg.classify_system(sys, t, P)
    S_eff = float(physics.effective_speed(np.exp(np.mean(np.log(P[ok][w]))), sys))
    r0 = dg.classify(t, P, V=sys.V, S_eff=S_eff, alpha=1.0)   # beta assumed 0

    e_m, e_0 = rm.f_out - true_f, r0.f_out - true_f
    rows.append((true_f, rm.f_out, e_m, rm.confidence, r0.f_out, e_0, r0.confidence))
    print(f"{true_f:>7.3f} {rm.f_out:>10.3f} {e_m:>+7.3f} {rm.confidence:>7} | "
          f"{r0.f_out:>9.3f} {e_0:>+7.3f} {r0.confidence:>7}")

rows = np.array([(r[0], r[1], r[2], r[4], r[5]) for r in rows])
print(f"\nmodel-beta: max |err| = {np.max(np.abs(rows[:,2])):.3f} "
      f"at true f={rows[np.argmax(np.abs(rows[:,2])),0]:.2f}")
print(f"assume-0  : max |err| = {np.max(np.abs(rows[:,4])):.3f} "
      f"at true f={rows[np.argmax(np.abs(rows[:,4])),0]:.2f}")
print("\nRead: does confidence track error? high->should be low error; "
      "low->should be where error is real; medium->label safe, split a lower bound.")
