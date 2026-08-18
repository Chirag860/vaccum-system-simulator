"""Step 3 demo: how leak + outgassing reshape the pumpdown, which term wins
where, and a measured RK45-vs-LSODA stiffness comparison.

Run:  python3 -m examples.step3_sources
"""

import os

import numpy as np

from vacsim import SystemConfig, run_pumpdown, integrate_pumpdown
from vacsim import units, physics

CFG = os.path.join(os.path.dirname(__file__), "configs")
sys = SystemConfig.from_yaml(os.path.join(CFG, "chamber_metal.yaml"))

t_end = 8.0 * 3600.0  # 8 hours -> long enough to see leak overtake outgassing
t, P = run_pumpdown(sys, t_end, n_points=1500)

# For contrast: same system with the sources switched off (pure step-2 curve).
sys_clean = SystemConfig(V=sys.V, S=sys.S, P0=sys.P0, P_ult=sys.P_ult)
_, P_clean = run_pumpdown(sys_clean, t_end, n_points=1500)

# The leak floor and the leak/outgassing crossover.
P_leak_floor = units.pa_to_mbar(sys.P_ult + sys.Q_leak / sys.S)
# Q_out(t)=Q_leak  =>  q_ref*A*(t_ref/t)^a = Q_leak  =>  solve for t.
o = sys.outgassing
t_cross = o.t_ref * (o.q_ref * o.area / sys.Q_leak) ** (1.0 / o.alpha)
print(f"leak floor P_ult + Q_leak/S = {P_leak_floor:.2e} mbar")
print(f"leak / outgassing crossover at t = {t_cross:.0f} s "
      f"({t_cross/3600:.1f} h)")

# The two SUPPLIES compete (pumping just balances their sum). Show which wins.
print(f"\n{'t':>8} {'P [mbar]':>11} | {'leak':>10} {'outgas':>10}  supply-limited")
print(f"{'[s]':>8} {'':>11} | {'[mbar*L/s]':>10} {'[mbar*L/s]':>10}")
for ts in (10, 60, 300, 1800, 3600, 10000, 20000, 28800):
    i = int(np.argmin(np.abs(t - ts)))
    d = physics.terms(t[i], P[i], sys)
    leak = units.pam3s_to_mbarls(d["leak"])
    out = units.pam3s_to_mbarls(d["outgassing"])
    who = "outgassing" if out > leak else "leak"
    # while pumping still dominates both, the system is pumping-limited
    if units.pam3s_to_mbarls(d["pumping"]) > 3 * (leak + out):
        who = "pumping"
    print(f"{t[i]:8.0f} {units.pa_to_mbar(P[i]):11.3e} | "
          f"{leak:10.2e} {out:10.2e}  {who}")

# --- measured stiffness comparison ---
print("\n--- stiffness: same answer, very different cost ---")
for method in ("LSODA", "RK45"):
    _, Pm, sol = integrate_pumpdown(sys, t_end, n_points=50,
                                    method=method, space="log")
    print(f"{method:6}  P_end={units.pa_to_mbar(Pm[-1]):.3e} mbar  "
          f"nfev={sol.nfev:7d}  steps~{len(sol.t)}  wall={sol.wall_time*1e3:6.1f} ms")

try:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.loglog(t, units.pa_to_mbar(P), lw=2, label="with leak + outgassing")
    ax.loglog(t, units.pa_to_mbar(P_clean), "k:", lw=1.2, label="no sources")
    ax.axhline(P_leak_floor, color="crimson", ls="--", lw=1, label="leak floor")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("pressure [mbar]")
    ax.set_title("Step 3: sources create a plateau, tail, and floor")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "step3_sources.png")
    fig.savefig(out, dpi=120)
    print(f"\nsaved plot -> {out}")
except Exception as e:  # pragma: no cover
    print(f"(plot skipped: {e})")
