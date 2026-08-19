"""Step 6 C3: the cost of a wrong alpha, and whether a mixed-alpha system is
detectable.

Run:  python3 -m examples.step6_C3_wrong_alpha
"""

import os

import matplotlib
matplotlib.use("Agg")
import numpy as np

from vacsim import SystemConfig, run_pumpdown, units
from vacsim import diagnostics as dg
from vacsim.sources import Outgassing, MultiOutgassing

V, S = 0.05, 0.05
P_ULT = units.mbar_to_pa(1e-9)
T_REF = 3600.0


def make(alpha, f):
    """Pure-outgassing-or-mixed system with outgassing fraction f (at t_ref)."""
    og = Outgassing(q_ref=units.outgas_rate_to_si(3e-8),
                    area=units.cm2_to_m2(8000.0), alpha=alpha)
    Q = og.throughput(T_REF)
    Q_leak = 0.0 if f >= 1 else Q * (1 - f) / f
    return SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ULT, Q_leak=Q_leak,
                        outgassing=og)


# ---- Part 1: metal-vs-elastomer error, both directions ----
print("=== C1/C3: f_out error from assuming the wrong alpha ===")
print(f"{'true f':>7} | {'metal sys':>20} | {'elastomer sys':>22}")
print(f"{'':>7} | {'as a=1':>9} {'as a=0.5':>10} | {'as a=0.5':>10} {'as a=1':>11}")
for f in (0.3, 0.5, 0.7, 0.9):
    sm = make(1.0, f)
    tm, Pm = run_pumpdown(sm, 2 * T_REF, n_points=3000)
    se = make(0.5, f)
    te, Pe = run_pumpdown(se, 2 * T_REF, n_points=3000)
    m_ok = dg.classify(tm, Pm, V=V, S_eff=S, alpha=1.0).f_out
    m_wr = dg.classify(tm, Pm, V=V, S_eff=S, alpha=0.5).f_out
    e_ok = dg.classify(te, Pe, V=V, S_eff=S, alpha=0.5).f_out
    e_wr = dg.classify(te, Pe, V=V, S_eff=S, alpha=1.0).f_out
    print(f"{f:>7.2f} | {m_ok:>9.2f} {m_wr:>10.2f} | {e_ok:>10.2f} {e_wr:>11.2f}")
print("scaling: f_out_est = f_out_true * alpha_true/alpha_assumed")
print("  assume 0.5 on metal  -> x2 (overestimate, clamps at 1)")
print("  assume 1.0 on elast. -> x0.5 (underestimate -> reads as more leak)")

# ---- Part 2: is a wrong alpha detectable? ----
print("\n=== C3 Part 2: detectability ===")
print("The tail slope is -alpha*f_out/(1+beta): alpha and f_out enter ONLY as")
print("their product. A single power-law tail of slope s is consistent with")
print("every (alpha, f_out) on alpha*f_out = -s*(1+beta). So for a SINGLE-alpha")
print("system a wrong alpha is STRUCTURALLY INVISIBLE -- no feature distinguishes")
print("'shallower because elastomer' from 'shallower because more leak'.")

# ---- Part 3: mixed-alpha system -- curvature? ----
print("\n=== C3 Part 3: mixed-alpha (metal a=1 + elastomer a=0.5 together) ===")
metal = Outgassing(units.outgas_rate_to_si(3e-8), units.cm2_to_m2(8000.0), 1.0)
elast = Outgassing(units.outgas_rate_to_si(3e-7), units.cm2_to_m2(2000.0), 0.5)
mix = MultiOutgassing((metal, elast))
sysX = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ULT, outgassing=mix)
t, P = run_pumpdown(sysX, 100 * 3600.0, n_points=8000)   # long, to see the bend
s = dg.loglog_slope(t, P)
print(f"{'t [s]':>9} {'P [mbar]':>11} {'local slope':>12}")
for ts in (100, 1000, 10000, 50000, 200000, 350000):
    i = int(np.argmin(np.abs(t - ts)))
    print(f"{t[i]:>9.0f} {units.pa_to_mbar(P[i]):>11.3e} {s[i]:>12.3f}")
# curvature = how much the local slope drifts across the tail
tail = (t > 200) & (t < t[-1])
drift = np.nanmax(s[tail]) - np.nanmin(s[tail])
print(f"local slope drifts by {abs(drift):.2f} across the tail "
      f"(from ~-1 metal-dominated to ~-0.5 elastomer-dominated)")

# ---- Part 4: what mixed alpha does to f_out ----
print("\n=== C3 Part 4: f_out error from a single-alpha assumption on a mix ===")
for ts in (1000, 20000, 200000):
    i = int(np.argmin(np.abs(t - ts)))
    tw = t[:i + 1]
    Pw = P[:i + 1]
    r1 = dg.classify(tw, Pw, V=V, S_eff=S, alpha=1.0)
    r05 = dg.classify(tw, Pw, V=V, S_eff=S, alpha=0.5)
    print(f"  at t={ts:>6}s (slope {s[i]:+.2f}): assume a=1 -> f_out={r1.f_out:.2f}"
          f" [{r1.regime}]   assume a=0.5 -> f_out={r05.f_out:.2f} [{r05.regime}]")
print("The pure-outgassing mix is read as leak/mixed depending on the assumed")
print("alpha AND on when you look -- the single-alpha method has no fixed answer.")

# plot slope drift
try:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.4))
    m = t > 50
    ax.semilogx(t[m], s[m], lw=2, label="local slope of mixed-alpha curve")
    ax.axhline(-1.0, color="grey", ls=":", label="metal (a=1)")
    ax.axhline(-0.5, color="crimson", ls=":", label="elastomer (a=0.5)")
    ax.set_xlabel("time [s]"); ax.set_ylabel("d ln P / d ln t")
    ax.set_title("C3: mixed-alpha tail drifts from -1 to -0.5 (curvature)")
    ax.legend(); ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "step6_C3_mixed_alpha.png")
    fig.savefig(out, dpi=120)
    print(f"\nsaved -> {out}")
except Exception as e:  # pragma: no cover
    print(f"(plot skipped: {e})")
