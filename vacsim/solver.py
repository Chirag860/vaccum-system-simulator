"""Numerical integration of the pumpdown ODE.

WHY THE DEFAULTS ARE WHAT THEY ARE (the step-3 numerics reckoning):

The RHS has a fast eigenvalue  d(dP/dt)/dP = -S_eff/V, with timescale
tau = V/S of seconds. But once gas loads pin the pressure near P_eq, the
SOLUTION only changes over the outgassing decay -- hours. An explicit method
(RK45) must keep its step ~ tau for STABILITY even though ACCURACY would allow
huge steps. That mismatch is stiffness. So:

  * method="LSODA": Adams for non-stiff stretches, BDF (implicit) when the
    problem stiffens -- it switches automatically, which is ideal here because
    the pumpdown IS non-stiff early (fast transient) and stiff late (plateau).
  * space="log": integrate y = ln(P) instead of P. Pressure spans 6+ decades;
    in log-space a single rtol gives uniform RELATIVE accuracy across all of
    them, and P = exp(y) can never go negative. Log-space fixes DYNAMIC RANGE;
    LSODA fixes STIFFNESS. They are independent -- we want both.

The step-3 comparison script measures RK45 vs LSODA (nfev, wall time) to show
this is empirical, not folklore.
"""

import time

import numpy as np
from scipy.integrate import solve_ivp

from . import physics
from .system import SystemConfig


def _make_rhs(sys: SystemConfig, space: str):
    """Return an solve_ivp fun(t, y) for the chosen state variable."""
    if space == "linear":
        def rhs(t, y):
            return [physics.dPdt(t, y[0], sys)]
        return rhs
    elif space == "log":
        # y = ln(P);  dy/dt = (dP/dt)/P
        def rhs(t, y):
            P = np.exp(y[0])
            return [physics.dPdt(t, P, sys) / P]
        return rhs
    raise ValueError("space must be 'linear' or 'log'")


def integrate_pumpdown(sys: SystemConfig, t_end: float, n_points: int = 400,
                       method: str = "LSODA", space: str = "log",
                       rtol: float = 1e-9, atol: float = 1e-12,
                       t_start: float = 0.0):
    """Low-level integrate. Returns (t, P, sol) where sol is the raw
    scipy OdeResult (carries nfev/njev/wall-time-relevant diagnostics).

    t_start > 0 is useful with outgassing, whose t^-alpha law is only valid
    after some initial time; start the clock a little after zero if desired.
    """
    t_eval = np.linspace(t_start, t_end, n_points)
    rhs = _make_rhs(sys, space)

    y0 = [np.log(sys.P0)] if space == "log" else [sys.P0]

    wall0 = time.perf_counter()
    sol = solve_ivp(rhs, (t_start, t_end), y0, method=method,
                    t_eval=t_eval, rtol=rtol, atol=atol)
    sol.wall_time = time.perf_counter() - wall0

    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")

    P = np.exp(sol.y[0]) if space == "log" else sol.y[0]
    return sol.t, P, sol


def run_pumpdown(sys: SystemConfig, t_end: float, n_points: int = 400,
                 method: str = "LSODA", space: str = "log",
                 rtol: float = 1e-9, atol: float = 1e-12, t_start: float = 0.0):
    """Integrate P(t). Returns (t [s], P [Pa]). Thin wrapper over
    integrate_pumpdown for the common case where you don't need `sol`."""
    t, P, _ = integrate_pumpdown(sys, t_end, n_points, method, space,
                                 rtol, atol, t_start)
    return t, P
