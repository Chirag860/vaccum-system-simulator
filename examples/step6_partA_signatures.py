"""Step 6, Part A: the two curve signatures, tuned to the SAME 1 h base pressure.

Pure leak vs pure outgassing on the same clean system (constant S, no tube so
beta = 0, tiny P_ult). Both hit the same pressure at t = 1 h; the SHAPE is what
tells them apart.

Run:  python3 -m examples.step6_partA_signatures
"""

import os

import matplotlib
matplotlib.use("Agg")
import numpy as np

from vacsim import SystemConfig, run_pumpdown, units
from vacsim.sources import Outgassing

# Clean system: constant 50 L/s-ish pump, tiny ultimate, no tube.
V, S, P_ult = 0.05, 0.05, units.mbar_to_pa(1e-9)
ALPHA, T_REF = 1.0, 3600.0

# Outgassing config (metal, alpha=1).
outg = Outgassing(q_ref=units.outgas_rate_to_si(3e-8),
                  area=units.cm2_to_m2(8000.0), alpha=ALPHA)
Q_out_1h = outg.throughput(T_REF)                     # gas load at 1 h

# Leak config tuned so the constant leak == outgassing load AT 1 h
# => both reach the same pressure at t = 1 h.
Q_leak = Q_out_1h

sys_leak = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ult, Q_leak=Q_leak)
sys_outg = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ult, outgassing=outg)

t_end = 4 * T_REF
t, P_leak = run_pumpdown(sys_leak, t_end, n_points=3000)
_, P_outg = run_pumpdown(sys_outg, t_end, n_points=3000)

i1h = int(np.argmin(np.abs(t - T_REF)))
print(f"base pressure at 1 h:")
print(f"  leak       : {units.pa_to_mbar(P_leak[i1h]):.3e} mbar")
print(f"  outgassing : {units.pa_to_mbar(P_outg[i1h]):.3e} mbar   (tuned equal)")
print(f"\nshapes on log-log:")
print(f"  leak       : flattens to a constant floor  (slope -> 0)")
print(f"  outgassing : keeps sliding down a straight line (slope -> -alpha = -1)")
print(f"  they cross at 1 h: outgassing is ABOVE before, BELOW after.")
print(f"\nWhat the engineer sees: a pressure that STOPS falling is a leak (or the")
print(f"pump's ultimate); a pressure that KEEPS falling as a straight power law")
print(f"is outgassing.")

try:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.loglog(t, units.pa_to_mbar(P_leak), lw=2, label="pure leak (constant Q)")
    ax.loglog(t, units.pa_to_mbar(P_outg), lw=2, label="pure outgassing (Q ~ 1/t)")
    ax.axvline(T_REF, color="grey", ls=":", lw=1)
    P1h = units.pa_to_mbar(P_leak[i1h])
    ax.plot(T_REF, P1h, "ko", ms=8, zorder=5)
    ax.annotate("same pressure here —\na single reading\ncan't tell them apart",
                xy=(T_REF, P1h), xytext=(300, P1h * 6),
                fontsize=9, ha="center",
                arrowprops=dict(arrowstyle="->", color="black", lw=1))
    ax.set_xlabel("time [s]"); ax.set_ylabel("pressure [mbar]")
    ax.set_title("Step 6A: leak vs outgassing — same 1 h base, opposite shapes")
    ax.legend(loc="lower left"); ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "step6_signatures.png")
    fig.savefig(out, dpi=120)
    print(f"\nsaved -> {out}")
except Exception as e:  # pragma: no cover
    print(f"(plot skipped: {e})")
