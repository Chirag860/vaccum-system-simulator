"""Step 5 demo: full pumpdown overview figure for the tube-throttled chamber.

Run:  python3 -m examples.step5_plots
Produces examples/step5_overview.png (2x2: pressure semilog + loglog,
gas-load lines, gas-load stack).
"""

import os

import matplotlib
matplotlib.use("Agg")

from vacsim import SystemConfig, run_pumpdown
from vacsim import plotting, analysis, units

CFG = os.path.join(os.path.dirname(__file__), "configs")
sys = SystemConfig.from_yaml(os.path.join(CFG, "chamber_with_tube.yaml"))

t, P = run_pumpdown(sys, 8 * 3600.0, n_points=2000)

# Report the crossover times the plots show.
b = analysis.breakdown(sys, t, P)
x_load = analysis.pumping_limited_end(t, b["pumping"], b["total_source"])
x_leak = analysis.crossings(t, b["outgassing"], b["leak"])
print("pumping-limited until t =",
      f"{x_load:.0f} s ({x_load/60:.1f} min)" if x_load else "(whole window)")
print("outgassing -> leak-limited at t =",
      ", ".join(f"{x:.0f} s ({x/3600:.1f} h)" for x in x_leak) or "(none)")

fig = plotting.plot_overview(sys, t, P, title="Chamber + tube: pumpdown overview")
out = os.path.join(os.path.dirname(__file__), "step5_overview.png")
fig.savefig(out, dpi=110)
print(f"saved -> {out}")
