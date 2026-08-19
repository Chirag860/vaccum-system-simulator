"""Step 6 C2: minimum record length before the classifier is reliable.

Everything in units of tau = V/S_eff so it generalizes. Truncate a known curve
at t_end = k*tau for increasing k, classify each truncation, and find:
  k_valid : first k where the result is not "insufficient data"
  k_high  : first k where confidence == "high"
  k_good  : first k where |est - true_f_at_end| < 0.1 and stays there
The safety property: k_high must NOT come before k_good.

Constant-S, no tube (beta = 0 exactly), so this isolates DURATION.

Run:  python3 -m examples.step6_C2_min_duration
"""

import numpy as np

from vacsim import SystemConfig, run_pumpdown, units
from vacsim import diagnostics as dg
from vacsim.sources import Outgassing

V, S = 0.05, 0.05            # tau = V/S = 1 s
TAU = V / S
P_ULT = units.mbar_to_pa(1e-9)
outg = Outgassing(q_ref=units.outgas_rate_to_si(3e-8),
                  area=units.cm2_to_m2(8000.0), alpha=1.0)
Q_OUT_REF = outg.throughput(3600.0)

KS = [3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300, 500, 1000, 2000]


def true_f_at(sys, t_end):
    qo = sys.outgassing.throughput(t_end) if sys.outgassing else 0.0
    tot = qo + sys.Q_leak
    return qo / tot if tot > 0 else 0.0


def run_config(name, sys):
    kmax = KS[-1]
    t, P = run_pumpdown(sys, kmax * TAU, n_points=20000)
    pos = t > 0
    tt, PP = t[pos], P[pos]
    # dive length: where the tail begins on the full curve (past the dive)
    idx0 = dg._tail_mask(tt, PP)
    tail_start_tau = tt[idx0][0] / TAU
    dive_pred = np.log(sys.P0 / PP[idx0][0])              # tau, ~ln(P0/P_tail)
    print(f"\n### {name}")
    print(f"    tail begins ~{tail_start_tau:.0f} tau  (predicted dive "
          f"ln(P0/P_tail) = {dive_pred:.0f} tau)")
    print(f"{'k=t/tau':>8} {'est':>7} {'true@end':>9} {'err':>7} {'conf':>7} {'valid':>6}")
    k_valid = k_high = k_good = None
    for k in KS:
        m = t <= k * TAU
        if m.sum() < 10:
            continue
        r = dg.classify(t[m], P[m], V=sys.V, S_eff=S, alpha=1.0, P_ult=P_ULT)
        tf = true_f_at(sys, t[m][-1])
        err = r.f_out - tf
        if r.valid and k_valid is None:
            k_valid = k
        if r.confidence == "high" and k_high is None:
            k_high = k
        if r.valid and abs(err) < 0.1 and k_good is None:
            k_good = k
        print(f"{k:>8} {r.f_out:>7.3f} {tf:>9.3f} {err:>+7.3f} "
              f"{r.confidence:>7} {str(r.valid):>6}")
    order = "SAFE (high not before good)" if (
        k_high is None or k_good is None or k_high >= k_good) else "UNSAFE!"
    print(f"  k_valid={k_valid}  k_high={k_high}  k_good={k_good}   -> {order}")
    return k_valid, k_high, k_good


# big leak (high floor) vs small leak (low floor)
run_config("pure leak, HIGH floor (~0.1 mbar, big leak)",
           SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ULT, Q_leak=0.5))
run_config("pure leak, LOW floor (~1e-4 mbar, small leak)",
           SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ULT, Q_leak=5e-4))
run_config("mixed (f_out ~ 0.5 at 1 h)",
           SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ULT, Q_leak=Q_OUT_REF,
                        outgassing=outg))
run_config("pure outgassing",
           SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ULT, outgassing=outg))
