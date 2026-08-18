"""Step 4 demo: tube conductance across flow regimes, and how it throttles
the pump. Run:  python3 -m examples.step4_conductance
"""

import os

import numpy as np

from vacsim import SystemConfig, run_pumpdown
from vacsim import units, physics
from vacsim import conductance as cd

CFG = os.path.join(os.path.dirname(__file__), "configs")
sys = SystemConfig.from_yaml(os.path.join(CFG, "chamber_with_tube.yaml"))
tube, gas = sys.tube, sys.gas

print(f"tube: d={tube.d*1e3:.0f} mm, L={tube.L*1e3:.0f} mm, "
      f"pump={units.m3ps_to_lps(sys.S):.0f} L/s")
print(f"\n{'P [mbar]':>10} {'Kn':>9} {'regime':>12} "
      f"{'C [L/s]':>9} {'S_eff [L/s]':>11}")
for P_mbar in (1000, 100, 10, 1, 0.1, 1e-2, 1e-3, 1e-4):
    P = units.mbar_to_pa(P_mbar)
    Kn = cd.knudsen(P, tube, gas)
    w = cd.molecular_weight(P, tube, gas)
    regime = "viscous" if w < 0.05 else ("molecular" if w > 0.95 else "transitional")
    C = cd.tube_conductance(P, tube, gas)
    S_eff = physics.effective_speed(P, sys)
    print(f"{P_mbar:10.0e} {Kn:9.2e} {regime:>12} "
          f"{units.m3ps_to_lps(C):9.2f} {units.m3ps_to_lps(S_eff):11.2f}")

# Molecular-flow floor: conductance goes constant, capping S_eff.
C_mol = cd.molecular_conductance(tube, gas)
print(f"\nmolecular-flow tube conductance -> {units.m3ps_to_lps(C_mol):.2f} L/s "
      f"(caps S_eff no matter how big the pump)")

# Pumpdown: with tube vs without.
sys_no = SystemConfig(V=sys.V, S=sys.S, P0=sys.P0, P_ult=sys.P_ult,
                      Q_leak=sys.Q_leak, outgassing=sys.outgassing)
t_end = 8 * 3600.0
t, P_t = run_pumpdown(sys, t_end, n_points=1500)
_, P_n = run_pumpdown(sys_no, t_end, n_points=1500)
print(f"\n{'t [s]':>8} {'with tube':>12} {'no tube':>12}   [mbar]")
for ts in (30, 120, 600, 3600, 28800):
    i = int(np.argmin(np.abs(t - ts)))
    print(f"{t[i]:8.0f} {units.pa_to_mbar(P_t[i]):12.3e} "
          f"{units.pa_to_mbar(P_n[i]):12.3e}")

try:
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    Ps = np.logspace(5, -4, 500)
    a1.loglog(units.pa_to_mbar(Ps), units.m3ps_to_lps(cd.tube_conductance(Ps, tube, gas)),
              lw=2, label="blended C")
    a1.loglog(units.pa_to_mbar(Ps), units.m3ps_to_lps(cd.viscous_conductance(Ps, tube, gas)),
              "--", lw=1, label="viscous (∝P)")
    a1.axhline(units.m3ps_to_lps(C_mol), color="grey", ls=":", label="molecular floor")
    a1.set_xlabel("pressure [mbar]"); a1.set_ylabel("conductance [L/s]")
    a1.set_title("tube conductance vs pressure"); a1.legend(); a1.grid(True, which="both", alpha=0.3)
    a1.set_ylim(1e-1, 1e4)

    a2.loglog(t, units.pa_to_mbar(P_t), lw=2, label="with tube")
    a2.loglog(t, units.pa_to_mbar(P_n), "k:", lw=1.5, label="no tube")
    a2.set_xlabel("time [s]"); a2.set_ylabel("pressure [mbar]")
    a2.set_title("pumpdown: tube throttles the pump"); a2.legend(); a2.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "step4_conductance.png")
    fig.savefig(out, dpi=120)
    print(f"\nsaved plot -> {out}")
except Exception as e:  # pragma: no cover
    print(f"(plot skipped: {e})")
