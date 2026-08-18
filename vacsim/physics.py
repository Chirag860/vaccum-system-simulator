"""The core ODE right-hand side.

Governing equation (lumped, isothermal, single species):

    V * dP/dt = -S_eff * (P - P_ult) + Q_total

    dP/dt = ( -S_eff*(P - P_ult) + Q_total ) / V

STEP 1: S_eff = S (constant, no tube), Q_total = 0, P_ult from config.
The functions below are written so later steps only swap out how `S_eff` and
`Q_total` are computed -- the balance itself never changes.
"""

from . import conductance
from .system import SystemConfig


def pump_speed(P: float, sys: SystemConfig) -> float:
    """Bare pump volumetric speed at pressure P [m^3/s].

    STEP 2: constant S, or the S(P) datasheet curve if one is supplied.
    This is S_vol (volumetric speed); the approach to ultimate pressure is
    handled by the (P - P_ult) factor in the ODE, not here.
    """
    if sys.pump_curve is not None:
        return sys.pump_curve.speed(P)
    return sys.S


def effective_speed(P: float, sys: SystemConfig) -> float:
    """Effective pumping speed seen by the chamber at pressure P [m^3/s].

    With a connecting tube, the pump and tube are in series (resistances add):
        1/S_eff = 1/S_pump(P) + 1/C(P)
    Without a tube, S_eff = S_pump. Array-safe in P.
    """
    S_pump = pump_speed(P, sys)
    if sys.tube is None:
        return S_pump
    C = conductance.tube_conductance(P, sys.tube, sys.gas)
    return conductance.series(S_pump, C)


def outgassing_load(t: float, sys: SystemConfig) -> float:
    """Outgassing throughput at time t [Pa*m^3/s]. Time-dependent only."""
    if sys.outgassing is None:
        return 0.0
    return sys.outgassing.throughput(t)


def gas_load(t: float, P: float, sys: SystemConfig) -> float:
    """Total incoming gas throughput Q_total = leak + outgassing [Pa*m^3/s]."""
    return sys.Q_leak + outgassing_load(t, sys)


def terms(t, P, sys: SystemConfig) -> dict:
    """Throughput breakdown at (t, P), all [Pa*m^3/s]. Sign convention:
    pumping is what LEAVES; leak and outgassing are what ENTERS. Used by the
    stacked gas-load plot (step 5) and diagnostics (step 6).

    At steady state, pumping == leak + outgassing (removal balances supply)."""
    return {
        "pumping": effective_speed(P, sys) * (P - sys.P_ult),
        "leak": sys.Q_leak + 0.0 * P,          # broadcast if P is an array
        "outgassing": outgassing_load(t, sys) + 0.0 * P,
    }


def dPdt(t: float, P: float, sys: SystemConfig) -> float:
    """Right-hand side of the core ODE, dP/dt [Pa/s]."""
    S_eff = effective_speed(P, sys)
    Q = gas_load(t, P, sys)
    return (-S_eff * (P - sys.P_ult) + Q) / sys.V
