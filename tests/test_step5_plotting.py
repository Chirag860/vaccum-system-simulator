"""Step 5 verification: the analysis breakdown, and that plots render.

The plots themselves are visual, but the DATA behind them must be right:

  1. total_source = leak + outgassing, exactly.
  2. net = pumping - total_source, and net == -V*dP/dt (the ODE). We check net
     against a numerical derivative of the solved P(t).
  3. At equilibrium pumping -> total_source (net -> 0 relative to pumping).
  4. crossings() locates a known analytic crossover (the step-3 leak/outgassing
     crossover time t_ref*(q_ref*A/Q_leak)^(1/alpha)).
  5. Plot functions run headlessly and return matplotlib axes/figures.
"""

import os

import matplotlib
matplotlib.use("Agg")  # headless; no display needed for tests

import numpy as np

from vacsim import SystemConfig, run_pumpdown
from vacsim import analysis, plotting

CFG_DIR = os.path.join(os.path.dirname(__file__), "..", "examples", "configs")


def _load(name):
    return SystemConfig.from_yaml(os.path.join(CFG_DIR, name))


def test_total_source_is_leak_plus_outgassing():
    sys = _load("chamber_metal.yaml")
    t, P = run_pumpdown(sys, 3600.0, n_points=200)
    b = analysis.breakdown(sys, t, P)
    assert np.allclose(b["total_source"], b["leak"] + b["outgassing"])


def test_net_equals_minus_V_dPdt():
    sys = _load("chamber_metal.yaml")
    t, P = run_pumpdown(sys, 3600.0, n_points=3000)
    b = analysis.breakdown(sys, t, P)
    dPdt = np.gradient(P, t)
    # net == -V*dP/dt (removal minus supply). Compare away from the stiff start.
    m = t > 5.0
    ref = -sys.V * dPdt
    rel = np.abs(b["net"][m] - ref[m]) / (np.abs(ref[m]) + b["pumping"][m])
    assert np.nanmax(rel) < 5e-3


def test_equilibrium_pumping_matches_source():
    sys = _load("chamber_metal.yaml")
    t, P = run_pumpdown(sys, 3.0 * 3600.0, n_points=400)
    b = analysis.breakdown(sys, t, P)
    # Late in the run, removal ~ supply.
    rel = abs(b["pumping"][-1] - b["total_source"][-1]) / b["pumping"][-1]
    assert rel < 1e-2


def test_crossings_finds_leak_outgassing_crossover():
    sys = _load("chamber_metal.yaml")
    t, P = run_pumpdown(sys, 10 * 3600.0, n_points=8000)
    b = analysis.breakdown(sys, t, P)
    xs = analysis.crossings(t, b["outgassing"], b["leak"])
    o = sys.outgassing
    t_expected = o.t_ref * (o.q_ref * o.area / sys.Q_leak) ** (1.0 / o.alpha)
    assert len(xs) == 1
    assert np.isclose(xs[0], t_expected, rtol=1e-2)


def test_crossings_flat_when_no_crossing():
    t = np.linspace(0, 10, 50)
    assert analysis.crossings(t, np.ones_like(t) * 2, np.ones_like(t)) == []


def test_plots_render_headless():
    sys = _load("chamber_with_tube.yaml")
    t, P = run_pumpdown(sys, 3600.0, n_points=300)
    ax1 = plotting.plot_pressure(t, P, sys=sys)
    ax2 = plotting.plot_gas_loads(sys, t, P)
    ax3 = plotting.plot_load_stack(sys, t, P)
    fig = plotting.plot_overview(sys, t, P, title="test")
    assert ax1 is not None and ax2 is not None and ax3 is not None
    assert len(fig.axes) == 4
