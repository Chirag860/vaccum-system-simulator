"""Plotting for pumpdown results. Everything converts SI -> user units
(mbar, mbar*L/s) at the boundary here; the analysis/physics stay SI.

Functions take an optional `ax` so they compose into multi-panel figures and
stay testable (call with a headless Agg backend, assert on the returned axes).
"""

import numpy as np

from . import units, analysis
from .system import SystemConfig


def plot_pressure(t, P, ax=None, loglog=False, sys: SystemConfig = None,
                  label="pressure"):
    """Pressure vs time. semilog-y by default (the classic pumpdown plot);
    loglog=True to reveal power-law tails as straight lines."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4.2))
    P_mbar = units.pa_to_mbar(np.asarray(P))
    (ax.loglog if loglog else ax.semilogy)(t, P_mbar, lw=2, label=label)
    # Mark the leak floor if we can compute it (constant-speed systems).
    if sys is not None and sys.Q_leak > 0 and sys.S is not None:
        floor = units.pa_to_mbar(sys.P_ult + sys.Q_leak / sys.S)
        ax.axhline(floor, color="crimson", ls="--", lw=1,
                   label=f"leak floor {floor:.1e} mbar")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("pressure [mbar]")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    return ax


def plot_gas_loads(sys: SystemConfig, t, P, ax=None):
    """Log-log throughput of every term vs time. The crossings ARE the regime
    transitions: where 'pumping' meets the gas load you go from pumping-limited
    to gas-load-limited; where 'outgassing' meets 'leak' you go from
    outgassing-limited to leak-limited."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4.2))
    b = analysis.breakdown(sys, t, P)
    to = units.pam3s_to_mbarls
    ax.loglog(t, to(b["pumping"]), lw=2, label="pumping (removal)")
    ax.loglog(t, to(b["outgassing"]), lw=2, label="outgassing")
    if sys.Q_leak > 0:
        ax.loglog(t, to(b["leak"]), lw=2, label="leak")
    ax.loglog(t, to(b["total_source"]), "k:", lw=1.5, label="total gas load")

    # Mark where pumping merges onto the gas load (leaves pumping-limited).
    x = analysis.pumping_limited_end(t, b["pumping"], b["total_source"])
    if x is not None:
        ax.axvline(x, color="grey", ls="--", lw=1)
        ax.text(x, ax.get_ylim()[1], "  pumping≈2×load", rotation=90,
                va="top", ha="left", fontsize=8, color="grey")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("throughput [mbar*L/s]")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    return ax


def plot_load_stack(sys: SystemConfig, t, P, ax=None):
    """Normalized (100%) composition of the incoming gas load over time: what
    FRACTION of the gas load is outgassing vs leak. Sidesteps the huge dynamic
    range of the absolute throughputs and shows the handover cleanly -- early
    the load is nearly all outgassing; it crosses to leak-dominated at the
    outgassing=leak time. (Absolute throughputs live in plot_gas_loads.)"""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4.2))
    b = analysis.breakdown(sys, t, P)
    total = np.where(b["total_source"] > 0, b["total_source"], 1.0)
    f_out = b["outgassing"] / total
    f_leak = b["leak"] / total
    ax.stackplot(t, f_out, f_leak, labels=["outgassing", "leak"], alpha=0.8)
    # Mark the 50/50 handover.
    x = analysis.crossings(t, b["outgassing"], b["leak"])
    for xv in x:
        ax.axvline(xv, color="k", ls="--", lw=1)
        ax.text(xv, 1.01, f" {xv/3600:.1f} h", fontsize=8, va="bottom")
    ax.set_xscale("log")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("fraction of gas load")
    ax.set_ylim(0, 1)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="center left")
    return ax


def plot_overview(sys: SystemConfig, t, P, title="pumpdown"):
    """2x2 overview: semilog P(t), loglog P(t), gas-load lines, load stack.
    Returns the Figure."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    plot_pressure(t, P, ax=axes[0, 0], loglog=False, sys=sys, label="P(t)")
    axes[0, 0].set_title("pressure vs time (semilog)")
    plot_pressure(t, P, ax=axes[0, 1], loglog=True, sys=sys, label="P(t)")
    axes[0, 1].set_title("pressure vs time (log-log): tails are straight lines")
    plot_gas_loads(sys, t, P, ax=axes[1, 0])
    axes[1, 0].set_title("throughput of each term")
    plot_load_stack(sys, t, P, ax=axes[1, 1])
    axes[1, 1].set_title("gas-load composition")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig
