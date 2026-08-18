"""Validation against published data / methods.

Run:  python3 -m examples.step7_validation

(1) Reproduces the Leybold published pump-down worked example (tau and t_p).
(2) Confirms the full numerical pipeline matches the published closed-form
    rough-vacuum pump-down time across 5 decades.
(3) Surfaces the published physical-value anchors already in the test suite.
"""

import os

import matplotlib
matplotlib.use("Agg")
import numpy as np

from vacsim import SystemConfig, run_pumpdown, units
from vacsim import validation as val
from vacsim.conductance import Tube, molecular_conductance_long
from vacsim.gas import AIR_20C

CFG = os.path.join(os.path.dirname(__file__), "configs")
sys = SystemConfig.from_yaml(os.path.join(CFG, "leybold_example.yaml"))

tau = sys.tau
print("=== (1) Leybold worked example ===")
print(f"tau = V/S           : sim {tau:.1f} s   | Leybold nomogram 120 s")

# Headline pump-down time. The 18.5-min figure corresponds to ~0.1 mbar.
t_sim, P_sim = run_pumpdown(sys, 12 * tau, n_points=8000)
for p_mbar in (1.0, 0.1):
    p = units.mbar_to_pa(p_mbar)
    t_hit = val.time_to_pressure(t_sim, P_sim, p)
    print(f"time to {p_mbar:>4} mbar     : sim {t_hit:6.0f} s = {t_hit/60:4.1f} min")
print("Leybold headline t_p : ~18.5 min  (our 0.1 mbar time above)")

print("\n=== (2) Pipeline vs published closed-form pump-down time ===")
targets = units.mbar_to_pa(np.array([100, 10, 1, 0.5, 0.1]))
rep, sim_t, ana_t = val.validate_roughing_time(sys, targets)
print(f"max relative time error (5 decades): {rep['max_rel_time_err']*100:.3f} %")
for pm, st, at in zip((100, 10, 1, 0.5, 0.1), sim_t, ana_t):
    print(f"  {pm:>5} mbar : sim {st:7.1f} s   formula {at:7.1f} s")

print("\n=== (3) Published physical-value anchors (also in tests) ===")
# Molecular tube conductance vs O'Hanlon's air rule C[L/s] = 12.1 d^3/L (cm).
tube = Tube(d=0.10, L=1.00)  # 10 cm x 100 cm
C = units.m3ps_to_lps(molecular_conductance_long(tube, AIR_20C))
print(f"molecular C (10x100 cm): sim {C:.1f} L/s | O'Hanlon 12.1*d^3/L = 121 L/s")
lam_P = AIR_20C.mean_free_path(1.0) * 1.0
print(f"air mean-free-path*P    : sim {lam_P:.2e} Pa*m | published ~6.6e-3 Pa*m")

# Overlay plot: sim vs published closed-form, with the two Leybold anchors.
try:
    import matplotlib.pyplot as plt
    t = np.linspace(0, 12 * tau, 500)
    P_form = sys.P_ult + (sys.P0 - sys.P_ult) * np.exp(-t / tau)
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.semilogy(t_sim, units.pa_to_mbar(P_sim), lw=2, label="vacsim (numerical)")
    ax.semilogy(t, units.pa_to_mbar(P_form), "k--", lw=1,
                label="Leybold/O'Hanlon closed form")
    ax.plot(tau, units.pa_to_mbar(sys.P_ult + (sys.P0 - sys.P_ult) / np.e),
            "r*", ms=13, label="tau = 120 s (published)")
    t01 = val.time_to_pressure(t_sim, P_sim, units.mbar_to_pa(0.1))
    ax.plot(t01, 0.1, "gD", ms=9, label=f"t_p = {t01/60:.1f} min (~Leybold 18.5)")
    ax.set_xlabel("time [s]"); ax.set_ylabel("pressure [mbar]")
    ax.set_title("Validation: vacsim vs Leybold published pump-down example")
    ax.legend(); ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "step7_validation.png")
    fig.savefig(out, dpi=120)
    print(f"\nsaved -> {out}")
except Exception as e:  # pragma: no cover
    print(f"(plot skipped: {e})")
