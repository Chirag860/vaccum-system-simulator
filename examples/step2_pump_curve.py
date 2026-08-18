"""Step 2 demo: ultimate pressure + realistic S(P), driven from YAML.

Run:  python3 -m examples.step2_pump_curve

Shows three things on one log-P plot:
  - step-1 ideal (constant S, no floor): straight line, dives forever
  - constant S + P_ult: same start, then knees over onto the P_ult floor
  - S(P) curve + P_ult: floor is the same, slope differs where S differs
"""

import os

import numpy as np

from vacsim import SystemConfig, run_pumpdown
from vacsim import units

CFG = os.path.join(os.path.dirname(__file__), "configs")

sys_const = SystemConfig.from_yaml(os.path.join(CFG, "rotary_constant.yaml"))
sys_curve = SystemConfig.from_yaml(os.path.join(CFG, "rotary_curve.yaml"))

# Integrate long enough to reach the floor. Use constant-pump tau as a clock.
t_end = 15 * sys_const.tau
t_c, P_c = run_pumpdown(sys_const, t_end, n_points=800)
t_v, P_v = run_pumpdown(sys_curve, t_end, n_points=800)

# Step-1 ideal for contrast (no floor): reuse constant sys but P_ult=0.
sys_ideal = SystemConfig(V=sys_const.V, S=sys_const.S, P0=sys_const.P0)
t_i, P_i = run_pumpdown(sys_ideal, t_end, n_points=800)

print(f"tau (constant pump) = {sys_const.tau:.2f} s, "
      f"P_ult = {units.pa_to_mbar(sys_const.P_ult):.1e} mbar")
print(f"{'t [s]':>8} {'ideal':>12} {'const+ult':>12} {'curve+ult':>12}   [mbar]")
for frac in (0, 2, 5, 10, 14):
    ts = frac * sys_const.tau
    i = int(np.argmin(np.abs(t_c - ts)))
    print(f"{t_c[i]:8.1f} {units.pa_to_mbar(P_i[i]):12.3e} "
          f"{units.pa_to_mbar(P_c[i]):12.3e} {units.pa_to_mbar(P_v[i]):12.3e}")

try:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.semilogy(t_i, units.pa_to_mbar(P_i), "k:", lw=1.2, label="ideal (no floor)")
    ax.semilogy(t_c, units.pa_to_mbar(P_c), lw=2, label="const S + P_ult")
    ax.semilogy(t_v, units.pa_to_mbar(P_v), lw=2, label="S(P) curve + P_ult")
    ax.axhline(units.pa_to_mbar(sys_const.P_ult), color="grey", ls="--", lw=1)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("pressure [mbar]")
    ax.set_title("Step 2: ultimate pressure + S(P) curve")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "step2_pump_curve.png")
    fig.savefig(out, dpi=120)
    print(f"saved plot -> {out}")
except Exception as e:  # pragma: no cover
    print(f"(plot skipped: {e})")
