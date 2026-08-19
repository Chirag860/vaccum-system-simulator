"""Gap 1: tolerance convergence on the FULL stiff config.

The bare-pumpdown analytic check is exact in log-space and proves nothing about
the stiff regime. The stiff part is the crossover, where outgassing decays while
S(P) crosses flow regimes. Re-run the full config (outgassing + leak + tube) at
rtol 1e-6, 1e-9, 1e-12 with IDENTICAL output sampling, and see whether the
crossover time and 1 h base pressure move with tolerance.

Run:  python3 -m examples.gap1_tolerance_convergence
"""

import os

import numpy as np

from vacsim import SystemConfig, integrate_pumpdown, units
from vacsim import analysis

CFG = os.path.join(os.path.dirname(__file__), "configs")
sys = SystemConfig.from_yaml(os.path.join(CFG, "chamber_with_tube.yaml"))

t_end = 8 * 3600.0
n_points = 8000                     # fixed sampling: only rtol varies

print(f"config: chamber_with_tube (outgassing + leak + tube), t_end={t_end/3600:.0f} h")
print(f"{'rtol':>7} {'crossover t [s]':>16} {'P(1h) [mbar]':>15} "
      f"{'leak/outgas cross [s]':>22} {'nfev':>8}")

ref = {}
rows = []
for rtol in (1e-6, 1e-9, 1e-12):
    t, P, sol = integrate_pumpdown(sys, t_end, n_points=n_points,
                                   rtol=rtol, atol=1e-14)
    b = analysis.breakdown(sys, t, P)
    x_cross = analysis.pumping_limited_end(t, b["pumping"], b["total_source"])
    x_leak = analysis.crossings(t, b["outgassing"], b["leak"])
    x_leak = x_leak[0] if x_leak else float("nan")
    p1h = units.pa_to_mbar(P[np.argmin(np.abs(t - 3600.0))])
    rows.append((rtol, x_cross, p1h, x_leak, sol.nfev))
    print(f"{rtol:>7.0e} {x_cross:>16.4f} {p1h:>15.6e} {x_leak:>22.2f} {sol.nfev:>8d}")

# Convergence: compare against the tightest tolerance (1e-12).
xc_ref, p_ref, xl_ref = rows[-1][1], rows[-1][2], rows[-1][3]
print("\nrelative change vs rtol=1e-12 (the reference):")
for rtol, xc, p1h, xl, _ in rows[:-1]:
    d_xc = abs(xc - xc_ref) / xc_ref
    d_p = abs(p1h - p_ref) / p_ref
    d_xl = abs(xl - xl_ref) / xl_ref
    print(f"  rtol {rtol:.0e}:  crossover {d_xc*100:.4f}%   "
          f"P(1h) {d_p*100:.4f}%   leak-cross {d_xl*100:.4f}%")

print("\nverdict: if crossover moves > ~1% the tolerance is doing physical work.")
