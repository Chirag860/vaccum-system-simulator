"""Step 6 demo: hand the diagnostic a curve, get back the limiting mechanism.

Run:  python3 -m examples.step6_diagnose
"""

import os

import matplotlib
matplotlib.use("Agg")
import numpy as np

from vacsim import SystemConfig, run_pumpdown, units
from vacsim import diagnostics as dg
from vacsim.sources import Outgassing


def show(name, sys, t_end):
    t, P = run_pumpdown(sys, t_end, n_points=2000)
    d = dg.diagnose(t, P, sys=sys)
    print(f"\n### {name}")
    print(d.report())


# 1. A leak, no outgassing.
show("leak-limited system",
     SystemConfig(V=0.05, S=0.005, P0=1e5, P_ult=units.mbar_to_pa(1e-5),
                  Q_leak=units.mbarls_to_pam3s(5e-5)),
     t_end=400.0)

# 2. Metal chamber outgassing (alpha=1), no leak.
show("metal outgassing (alpha=1)",
     SystemConfig(V=0.05, S=0.02, P0=1e3, P_ult=1e-7,
                  outgassing=Outgassing(units.outgas_rate_to_si(3e-8),
                                        units.cm2_to_m2(8000.0), alpha=1.0)),
     t_end=3600.0)

# 3. Elastomer-sealed chamber (alpha=0.5).
show("elastomer outgassing (alpha=0.5)",
     SystemConfig(V=0.05, S=0.02, P0=1e3, P_ult=1e-7,
                  outgassing=Outgassing(units.outgas_rate_to_si(3e-7),
                                        units.cm2_to_m2(2000.0), alpha=0.5)),
     t_end=3600.0)

# 4. At the pump's genuine ultimate -- must NOT be mislabeled a leak.
show("at pump ultimate (no leak, no outgassing)",
     SystemConfig(V=0.05, S=0.005, P0=1e5, P_ult=units.mbar_to_pa(1e-3)),
     t_end=400.0)

# --- rate-of-rise: the bench test that separates leak from outgassing ---
print("\n### rate-of-rise (valve off the pump)")
leak = SystemConfig(V=0.05, S=0.02, P0=1e3, P_ult=1e-7,
                    Q_leak=units.mbarls_to_pam3s(5e-5))
outg = SystemConfig(V=0.05, S=0.02, P0=1e3, P_ult=1e-7,
                    outgassing=Outgassing(units.outgas_rate_to_si(3e-8),
                                          units.cm2_to_m2(8000.0), alpha=1.0))
for name, s in (("leak", leak), ("outgassing", outg)):
    tau, P = dg.rate_of_rise(s, t0=600.0, duration=10800.0, n=300)
    a = dg.analyze_rate_of_rise(tau, P, s.V)
    shape = "LINEAR -> leak" if a["linear_r2"] > 0.999 else "CONCAVE -> outgassing"
    print(f"  {name:11s}: linear_r2={a['linear_r2']:.4f}  "
          f"start/late slope={a['start_slope']/a['late_slope']:.2f}  => {shape}")

try:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, s in (("leak (constant Q)", leak), ("outgassing (decaying Q)", outg)):
        tau, P = dg.rate_of_rise(s, t0=600.0, duration=10800.0, n=300)
        ax.plot(tau, units.pa_to_mbar(P), lw=2, label=name)
    ax.set_xlabel("time since valve-close [s]")
    ax.set_ylabel("pressure [mbar]")
    ax.set_title("Rate-of-rise: leak is straight, outgassing curves over")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "step6_rate_of_rise.png")
    fig.savefig(out, dpi=120)
    print(f"\nsaved -> {out}")
except Exception as e:  # pragma: no cover
    print(f"(plot skipped: {e})")
