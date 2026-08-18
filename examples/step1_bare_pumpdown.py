"""Step 1 demo: bare pumpdown vs the analytic exponential.

Run:  python -m examples.step1_bare_pumpdown
(from the project root, so the `vacsim` package is importable)
"""

import numpy as np

from vacsim import SystemConfig, run_pumpdown
from vacsim import units

# Config in USER units (mbar / L / L/s). This is the only place non-SI appears.
user_config = {
    "volume_L": 50.0,        # 50 litre chamber
    "pump_speed_Lps": 5.0,   # 5 L/s constant pump speed
    "P0_mbar": 1000.0,       # start near atmosphere
}

sys = SystemConfig.from_user_config(user_config)

print(f"tau = V/S = {sys.tau:.3f} s   (pressure falls by 1/e each tau)")

t, P = run_pumpdown(sys, t_end=8 * sys.tau, n_points=400)
P_exact = sys.P0 * np.exp(-(sys.S / sys.V) * t)

# Report a few checkpoints back in mbar.
print(f"{'t [s]':>8} {'t/tau':>6} {'P sim [mbar]':>14} {'P exact [mbar]':>16}")
for frac in (0, 1, 2, 4, 6):
    ts = frac * sys.tau
    i = int(np.argmin(np.abs(t - ts)))
    print(f"{t[i]:8.2f} {t[i]/sys.tau:6.2f} "
          f"{units.pa_to_mbar(P[i]):14.4e} {units.pa_to_mbar(P_exact[i]):16.4e}")

max_rel = np.max(np.abs(P - P_exact) / np.maximum(P_exact, 1e-30))
print(f"\nmax relative error vs analytic: {max_rel:.2e}")

# Optional plot if matplotlib is handy (log P vs t -> straight line for pure pumpdown).
try:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(t, units.pa_to_mbar(P), lw=2, label="simulated")
    ax.semilogy(t, units.pa_to_mbar(P_exact), "k--", lw=1, label="analytic")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("pressure [mbar]")
    ax.set_title("Step 1: bare pumpdown  P = P0 exp(-S t / V)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = "examples/step1_pumpdown.png"
    fig.savefig(out, dpi=120)
    print(f"saved plot -> {out}")
except Exception as e:  # pragma: no cover
    print(f"(plot skipped: {e})")
