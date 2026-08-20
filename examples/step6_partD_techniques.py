"""Step 6 Part D: the one figure that proves the closing argument.

The C5 pair -- a pump AT ITS ULTIMATE and a chamber with a LEAK, tuned to the
same floor -- have IDENTICAL flat pumpdown curves (curve shape cannot tell them
apart). Change the boundary condition: valve the pump off and watch the
rate-of-rise. The leak rises linearly (constant Q accumulating); the pump floor
does not (no gas source). Separation by time signature under isolation -- the
independent information a passive pumpdown curve provably cannot contain.

Run:  python3 -m examples.step6_partD_techniques
"""

import os

import matplotlib
matplotlib.use("Agg")
import numpy as np

from vacsim import SystemConfig, run_pumpdown, units
from vacsim import diagnostics as dg

V, S = 0.05, 0.05
TAU = V / S
floor = units.mbar_to_pa(1e-3)

# Identical floors: one is the pump ultimate, one is a leak.
sys_ult = SystemConfig(V=V, S=S, P0=1e5, P_ult=floor)                       # at ultimate
sys_leak = SystemConfig(V=V, S=S, P0=1e5, P_ult=units.mbar_to_pa(1e-9),
                        Q_leak=floor * S)                                   # leak floor

# --- pumpdown: the two curves lie on top of each other ---
t_end = 200 * TAU
tu, Pu = run_pumpdown(sys_ult, t_end, n_points=3000)
tl, Pl = run_pumpdown(sys_leak, t_end, n_points=3000)

# --- rate-of-rise: valve off at t0, watch each rise ---
t0, dur = t_end, 100.0
tau_u, Pror_u = dg.rate_of_rise(sys_ult, t0=t0, duration=dur, n=200)
tau_l, Pror_l = dg.rate_of_rise(sys_leak, t0=t0, duration=dur, n=200)
a_l = dg.analyze_rate_of_rise(tau_l, Pror_l, V)
a_u = dg.analyze_rate_of_rise(tau_u, Pror_u, V)
print(f"pumpdown floor (both): {units.pa_to_mbar(Pu[-1]):.1e} mbar")
print(f"classify slope both  : "
      f"ult {dg.classify(tu,Pu,V=V,S_eff=S).slope:+.3f}, "
      f"leak {dg.classify(tl,Pl,V=V,S_eff=S).slope:+.3f}  (identical, flat)")
print(f"rate-of-rise linear R^2: leak {a_l['linear_r2']:.4f} (straight), "
      f"ult {a_u['linear_r2']:.4f}")
print(f"implied leak: leak {units.pam3s_to_mbarls(a_l['implied_Q_leak']):.2e}, "
      f"ult {units.pam3s_to_mbarls(a_u['implied_Q_leak']):.2e} mbar*L/s")

try:
    import matplotlib.pyplot as plt
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 4.6))

    # LEFT: pumpdown -- indistinguishable
    axL.semilogy(tu, units.pa_to_mbar(Pu), lw=4, alpha=0.5, label="pump at ultimate")
    axL.semilogy(tl, units.pa_to_mbar(Pl), lw=1.5, ls="--", label="chamber with leak")
    axL.axhline(units.pa_to_mbar(floor), color="grey", ls=":", lw=1)
    axL.set_xlabel("time [s]"); axL.set_ylabel("pressure [mbar]")
    axL.set_title("Pumpdown: identical flat curves")
    axL.legend(loc="upper right")
    axL.grid(True, which="both", alpha=0.3)
    axL.annotate("same floor, same shape —\ncurve shape cannot tell them apart",
                 xy=(t_end * 0.6, units.pa_to_mbar(floor)),
                 xytext=(t_end * 0.25, units.pa_to_mbar(floor) * 30),
                 fontsize=9, ha="center",
                 arrowprops=dict(arrowstyle="->", color="black"))

    # RIGHT: rate-of-rise -- separates
    axR.plot(tau_l, units.pa_to_mbar(Pror_l), lw=2, label="leak: linear rise")
    axR.plot(tau_u, units.pa_to_mbar(Pror_u), lw=2, label="pump ultimate: no rise")
    axR.set_xlabel("time since valve-close [s]"); axR.set_ylabel("pressure [mbar]")
    axR.set_title("Rate-of-rise (pump isolated): they separate")
    axR.legend(loc="upper left")
    axR.grid(True, alpha=0.3)
    axR.annotate("constant Q accumulates\n-> straight line = LEAK",
                 xy=(dur * 0.7, units.pa_to_mbar(Pror_l[int(0.7*len(tau_l))])),
                 xytext=(dur * 0.35, units.pa_to_mbar(Pror_l[-1]) * 0.55),
                 fontsize=9, ha="center",
                 arrowprops=dict(arrowstyle="->", color="black"))
    axR.annotate("no gas source -> flat\n= pump AT ULTIMATE", xy=(dur * 0.7, units.pa_to_mbar(floor)),
                 xytext=(dur * 0.35, units.pa_to_mbar(floor) * 2.2), fontsize=9, ha="center",
                 arrowprops=dict(arrowstyle="->", color="black"))

    fig.suptitle("Part D: rate-of-rise breaks the P_ult-vs-leak degeneracy that "
                 "curve shape cannot", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(os.path.dirname(__file__), "step6_partD_techniques.png")
    fig.savefig(out, dpi=120)
    print(f"\nsaved -> {out}")
except Exception as e:  # pragma: no cover
    print(f"(plot skipped: {e})")
