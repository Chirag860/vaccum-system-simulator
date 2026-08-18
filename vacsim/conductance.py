"""Round-tube conductance with flow-regime blending.

A tube's conductance C [m^3/s] depends on flow regime, set by the Knudsen
number Kn = lambda/d:

    Kn < 0.01     viscous (continuum)   C_visc = pi d^4 P_avg / (128 eta L)
    Kn > 1        molecular             C_mol  = pi v_bar d^3 / (12 L)  (long tube)
    0.01..1       transitional          blended

We BLEND the two asymptotic conductances with a smooth weight in log10(Kn)
rather than hard-switching. This is exact at both ends (where a pumpdown
spends most of its time) and continuous through the transition. KNOWN LIMIT:
the true conductance dips ~20% below both extrapolations near Kn~1 (the
"Knudsen minimum"); the smooth blend does not reproduce that dip. The
higher-fidelity fix is Knudsen's semi-empirical formula (Knudsen 1909; see
Roth, "Vacuum Technology"), whose coefficients we deliberately do not hardcode.

Regime thresholds Kn = 0.01 and Kn = 1 are the standard ones (O'Hanlon, "A
User's Guide to Vacuum Technology"; some texts use Kn=0.5 for the molecular
edge). All formulas are for a straight round tube; elbows/bends are ignored.
"""

from dataclasses import dataclass

import numpy as np

from .gas import GasProperties

# Regime boundaries in Knudsen number.
KN_VISCOUS = 0.01   # below -> viscous/continuum
KN_MOLECULAR = 1.0  # above -> free-molecular


@dataclass(frozen=True)
class Tube:
    """Straight round tube. SI units."""
    d: float  # inner diameter [m]
    L: float  # length [m]


def series(a, b):
    """Series (resistances add) combination of two conductances/speeds.
    Array-safe; returns 0 where the sum is 0 (e.g. a dead pump)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = a + b
    safe = np.where(denom > 0, denom, 1.0)
    return np.where(denom > 0, a * b / safe, 0.0)


def molecular_conductance_long(tube: Tube, gas: GasProperties):
    """Long round tube, free-molecular flow [m^3/s]:

        C = pi * v_bar * d^3 / (12 L)

    Valid for L >> d (transmission probability ~ 4d/3L). For air at 20 C this
    reduces to the familiar 12.1 * d^3/L [L/s] with d,L in cm.
    Ref: Chambers, "Modern Vacuum Physics"; O'Hanlon."""
    return np.pi * gas.mean_speed() * tube.d ** 3 / (12.0 * tube.L)


def aperture_conductance(tube: Tube, gas: GasProperties):
    """Thin-orifice (entrance) conductance, molecular flow [m^3/s]:

        C_ap = v_bar * A / 4 = pi v_bar d^2 / 16

    Put in series with the long-tube value to correct short tubes, whose
    entrance loss the long-tube formula ignores. Ref: O'Hanlon."""
    return gas.mean_speed() * np.pi * tube.d ** 2 / 16.0


def molecular_conductance(tube: Tube, gas: GasProperties):
    """Molecular-flow conductance including the entrance aperture (short-tube
    correction): 1/C = 1/C_long + 1/C_aperture. Reduces to C_long for L >> d."""
    return series(molecular_conductance_long(tube, gas),
                  aperture_conductance(tube, gas))


def viscous_conductance(P, tube: Tube, gas: GasProperties):
    """Long round tube, viscous/laminar (Poiseuille) flow [m^3/s]:

        C = pi d^4 P_avg / (128 eta L)

    Pressure-dependent (proportional to average pressure P_avg). In this lumped
    model P_avg is approximated by the chamber pressure P; that under-throttles
    the tube when it drops a large fraction of the pressure (C ~ S). Assumes
    laminar, isothermal, fully-developed flow. Ref: O'Hanlon; Roth."""
    return np.pi * tube.d ** 4 * P / (128.0 * gas.eta * tube.L)


def knudsen(P, tube: Tube, gas: GasProperties):
    """Knudsen number Kn = lambda(P)/d at chamber pressure P."""
    return gas.mean_free_path(P) / tube.d


def molecular_weight(P, tube: Tube, gas: GasProperties):
    """Blend weight w_mol in [0,1]: 0 in the viscous regime, 1 in the
    molecular regime, smooth (smoothstep) across the transition in log10(Kn)."""
    Kn = knudsen(P, tube, gas)
    x = np.log10(Kn)
    lo, hi = np.log10(KN_VISCOUS), np.log10(KN_MOLECULAR)
    s = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)  # smoothstep: C1-continuous at both ends


def tube_conductance(P, tube: Tube, gas: GasProperties):
    """Blended tube conductance at chamber pressure P [m^3/s]."""
    w = molecular_weight(P, tube, gas)
    Cv = viscous_conductance(P, tube, gas)
    Cm = molecular_conductance(tube, gas)
    return (1.0 - w) * Cv + w * Cm
