"""Gap 3: conductance regime switching (default = physical Knudsen additive).

Run:  python3 -m examples.gap3_conductance

  A. pump-limited (high P) vs conductance-limited (low P)
  B. S_eff(P) and beta = d ln S_eff/d ln P for the DEFAULT (Knudsen additive):
     monotonic, beta >= 0. Overlaid with the interpolating blend, which dips
     below the molecular floor and drives beta negative (the artifact we fixed).
  C. molecular formula + aperture correction magnitude at this L/d
  D. default (Knudsen) vs the interpolating blend: ~45% gap in the transition
  E. connect to Gap 2: predict the tail slope in a tube-limited (beta != 0) run
"""

import os

import matplotlib
matplotlib.use("Agg")
import numpy as np

from vacsim import SystemConfig, run_pumpdown, units
from vacsim import physics, analysis, diagnostics as dg
from vacsim import conductance as cd
from vacsim.conductance import Tube
from vacsim.gas import AIR_20C
from vacsim.sources import Outgassing

CFG = os.path.join(os.path.dirname(__file__), "configs")
sys = SystemConfig.from_yaml(os.path.join(CFG, "long_narrow_tube.yaml"))
tube, gas = sys.tube, sys.gas
Ld = tube.L / tube.d

# ---------------------------------------------------------------- A
print(f"=== A. pump-limited vs conductance-limited (d={tube.d*1e3:.0f}mm, "
      f"L={tube.L*1e3:.0f}mm, L/d={Ld:.0f}, pump={units.m3ps_to_lps(sys.S):.0f} L/s) ===")
print(f"{'P[mbar]':>9} {'Kn':>9} {'C[L/s]':>10} {'S_eff[L/s]':>11} {'limited by':>12}")
for pm in (1000, 1, 1e-2, 1e-4):
    P = units.mbar_to_pa(pm)
    C = units.m3ps_to_lps(cd.tube_conductance(P, tube, gas))
    Se = units.m3ps_to_lps(physics.effective_speed(P, sys))
    lim = "pump" if Se > 0.9 * units.m3ps_to_lps(sys.S) else (
          "tube (C)" if Se < 1.3 * C else "both")
    print(f"{pm:>9.0e} {cd.knudsen(P,tube,gas):>9.2e} {C:>10.3f} {Se:>11.3f} {lim:>12}")

# ---------------------------------------------------------------- B
Ps = np.logspace(np.log10(units.mbar_to_pa(2e3)), np.log10(units.mbar_to_pa(1e-5)), 600)
S_def = np.array([physics.effective_speed(P, sys) for P in Ps])   # default (Knudsen)
beta_def = np.array([analysis.speed_log_sensitivity(sys, P) for P in Ps])

# interpolating blend S_eff / beta, for contrast (the artifact)
def S_blend(P):
    return cd.series(sys.S, cd.blend_conductance(P, tube, gas))
def beta_blend_at(P, d=1e-3):
    return (np.log(S_blend(P*np.exp(d))) - np.log(S_blend(P*np.exp(-d)))) / (2*d)
S_bl = np.array([S_blend(P) for P in Ps])
beta_bl = np.array([beta_blend_at(P) for P in Ps])

print(f"\n=== B. default (Knudsen): the REAL, shallow Knudsen minimum ===")
Cmol = cd.molecular_conductance_long(tube, gas)
Ck = cd.tube_conductance(Ps, tube, gas)
Cb = cd.blend_conductance(Ps, tube, gas)
ik, ib = np.argmin(Ck), np.argmin(Cb)
print(f"   default: dip {(1-Ck[ik]/Cmol)*100:4.1f}% below C_mol at Kn={cd.knudsen(Ps[ik],tube,gas):.2f}"
      f"  -> real Knudsen minimum (lit. ~5% near Kn~1)")
print(f"   blend  : dip {(1-Cb[ib]/Cmol)*100:4.1f}% below C_mol at Kn={cd.knudsen(Ps[ib],tube,gas):.2f}"
      f"  -> exaggerated ~4x, mislocated")
print(f"   default min(beta) = {beta_def.min():+.4f}  (small -ve = the real minimum, NOT an artifact)")
print(f"   blend   min(beta) = {beta_bl.min():+.4f}  (large -ve = the artifact we removed)")

# ---------------------------------------------------------------- C
C_long = cd.molecular_conductance_long(tube, gas)
C_full = cd.molecular_conductance(tube, gas)
print(f"\n=== C. molecular formula & aperture correction ===")
print(f"   default uses long-tube molecular C_mol = pi*v*d^3/12L = "
      f"{units.m3ps_to_lps(C_long):.4f} L/s")
print(f"   aperture-corrected (short tubes)      = {units.m3ps_to_lps(C_full):.4f} L/s "
      f"({(1-C_full/C_long)*100:.1f}% lower at L/d={Ld:.0f}; add for L/d<~10-20)")

# ---------------------------------------------------------------- D
print(f"\n=== D. default (Knudsen additive) vs interpolating blend ===")
C_knud = cd.tube_conductance(Ps, tube, gas)         # default
C_blend = cd.blend_conductance(Ps, tube, gas)       # option
rel = np.abs(C_blend - C_knud) / C_knud
print(f"{'Kn':>10} {'Knudsen[L/s]':>13} {'blend[L/s]':>11} {'blend err':>10}")
for target_Kn in (0.01, 0.1, 1.0):
    i = int(np.argmin(np.abs(cd.knudsen(Ps, tube, gas) - target_Kn)))
    print(f"{cd.knudsen(Ps[i],tube,gas):>10.3f} {units.m3ps_to_lps(C_knud[i]):>13.3f} "
          f"{units.m3ps_to_lps(C_blend[i]):>11.3f} {rel[i]*100:>9.1f}%")
print(f"   worst-case blend error: {rel.max()*100:.1f}%  "
      f"at Kn={cd.knudsen(Ps[np.argmax(rel)],tube,gas):.2f}")

# ---------------------------------------------------------------- E
print(f"\n=== E. connect to Gap 2: tail slope in a tube-limited run ===")
outg = Outgassing(q_ref=units.outgas_rate_to_si(5e-5),
                  area=units.cm2_to_m2(10000.0), alpha=1.0)
f_target, t_ref = 0.85, 3600.0
Q_leak = outg.throughput(t_ref) * (1 - f_target) / f_target
sysE = SystemConfig(V=0.05, P0=1e5, P_ult=units.mbar_to_pa(1e-6),
                    Q_leak=Q_leak, outgassing=outg, S=10 * units.M3_PER_L,
                    tube=Tube(0.010, 1.000), gas=AIR_20C)
t, P = run_pumpdown(sysE, 2 * t_ref, n_points=6000, rtol=1e-6)
i = int(np.argmin(np.abs(t - t_ref)))
b = analysis.breakdown(sysE, t, P)
f_out = b["outgassing"][i] / b["total_source"][i]
beta = analysis.speed_log_sensitivity(sysE, P[i])
slope = dg.loglog_slope(t, P)[i]
Kn_tail = cd.knudsen(P[i], sysE.tube, sysE.gas)
regime = "viscous" if Kn_tail < 0.01 else ("molecular" if Kn_tail > 1 else "transitional")
print(f"   tail P={units.pa_to_mbar(P[i]):.2e} mbar, Kn={Kn_tail:.3f} ({regime}), "
      f"f_out={f_out:.3f}, beta={beta:.3f}")
print(f"   simple  -a*f_out           : {analysis.predicted_tail_slope(1.0,f_out,0.0):+.3f}")
print(f"   corrected -a*f_out/(1+beta): {analysis.predicted_tail_slope(1.0,f_out,beta):+.3f}")
print(f"   measured                   : {slope:+.3f}")

# plot
try:
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    Pm = units.pa_to_mbar(Ps)
    a1.loglog(Pm, units.m3ps_to_lps(S_def), lw=2, label="S_eff (default: Knudsen)")
    a1.loglog(Pm, units.m3ps_to_lps(S_bl), lw=1, ls="--", color="orange",
              label="S_eff (blend: dips below floor)")
    a1.axhline(units.m3ps_to_lps(sys.S), color="grey", ls=":", label="S_pump")
    a1.axhline(units.m3ps_to_lps(C_full), color="crimson", ls=":", label="C_molecular")
    a1.set_ylabel("S_eff [L/s]"); a1.legend(fontsize=8); a1.grid(True, which="both", alpha=0.3)
    a1.set_title(f"Gap 3: default Knudsen additive (d={tube.d*1e3:.0f}mm x {tube.L*1e3:.0f}mm)")
    a2.semilogx(Pm, beta_def, lw=2, label="beta (default: shallow real min ~-0.02)")
    a2.semilogx(Pm, beta_bl, lw=1, ls="--", color="orange", label="beta (blend: spurious -0.17)")
    a2.axhline(0, color="k", lw=0.8)
    a2.set_xlabel("pressure [mbar]"); a2.set_ylabel("beta = d ln S_eff/d ln P")
    a2.legend(fontsize=8); a2.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "gap3_conductance.png")
    fig.savefig(out, dpi=120)
    print(f"\nsaved -> {out}")
except Exception as e:  # pragma: no cover
    print(f"(plot skipped: {e})")
