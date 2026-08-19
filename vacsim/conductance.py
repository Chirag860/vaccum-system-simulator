"""Round-tube conductance with flow-regime handling.

A tube's conductance C [m^3/s] depends on flow regime, set by the Knudsen
number Kn = lambda/d:

    Kn < 0.01     viscous (continuum)   C_visc = pi d^4 P / (128 eta L)
    Kn > 1        molecular             C_mol  = pi v_bar d^3 / (12 L)  (long tube)
    0.01..1       transitional

DEFAULT MODEL -- tube_conductance() -- is the PHYSICAL Knudsen additive form
(knudsen_conductance):

    C = C_visc(P) + Z(P) * C_mol,   Z = (1 + 2.507 r/lam)/(1 + 3.095 r/lam)

which ADDS the viscous and molecular transport (the correct physics), is
monotonic in P, and has a continuous, non-negative d ln C / d ln P.

An interpolating smoothstep blend -- blend_conductance() -- is KEPT as an
explicit option but is NOT the default. It interpolates the two asymptotes,
(1-w)*C_visc + w*C_mol, instead of adding them, so near mid-transition it takes
~half of each while the physics keeps ~full viscous PLUS ~0.8*molecular. Result
(quantified in gap3, regression-tested in test_gap3): it UNDERESTIMATES C by up
to ~45% around Kn ~ 0.1, and produces a spurious sub-molecular dip in S_eff and
a spurious NEGATIVE d ln S_eff/d ln P (beta) in the transition. Since beta sets
the outgassing tail slope -- the step-6 diagnostic (see the slope identity in
analysis.predicted_tail_slope) -- that error is physical, not cosmetic. That is
why the additive form is the default.

Both forms agree at the asymptotes (molecular within a few %, viscous within
~10%), so base pressure and roughing endpoints were never the issue; only the
transition band (~Kn 0.01..1) differs.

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


def knudsen_conductance(P, tube: Tube, gas: GasProperties):
    """Knudsen's semi-empirical transition-region conductance [m^3/s] -- the
    DEFAULT model (tube_conductance delegates here):

        C = C_visc(P) + Z(P) * C_mol_long,
        Z = (1 + 2.507*(r/lambda)) / (1 + 3.095*(r/lambda)),   r = d/2.

    Physically ADDS viscous and molecular transport. Z -> 1 as P->0
    (free-molecular) and Z -> 2.507/3.095 = 0.810 as P->inf (viscous-slip
    residual), so C -> C_mol at low P and C -> C_visc at high P, monotonically.

    COEFFICIENTS & VALIDITY: 2.507 and 3.095 are Knudsen's empirical fit
    (M. Knudsen, Ann. Phys. 28, 75 (1909)); reproduced in Roth, "Vacuum
    Technology" (1990) and O'Hanlon, "A User's Guide to Vacuum Technology",
    3rd ed. Valid for a straight round LONG tube (L/d >~ 50), single gas, near
    room temperature, across the whole viscous->molecular transition, accurate
    to a few percent. It uses the LONG-tube molecular conductance (no entrance
    aperture); for short tubes (L/d < ~10-20) add the aperture correction (see
    molecular_conductance) -- negligible for long tubes."""
    r = 0.5 * tube.d
    lam = gas.mean_free_path(P)
    x = r / lam
    Z = (1.0 + 2.507 * x) / (1.0 + 3.095 * x)
    return viscous_conductance(P, tube, gas) + Z * molecular_conductance_long(tube, gas)


def blend_conductance(P, tube: Tube, gas: GasProperties):
    """Interpolating smoothstep blend [m^3/s] -- the NON-default alternative,
    kept for comparison/regression only:

        C = (1 - w)*C_visc + w*C_mol,   w = smoothstep(log10 Kn) over [0.01, 1].

    The smoothstep (vs a linear weight) keeps d(lnC)/d(lnP) continuous at the
    Kn boundaries, but the convex INTERPOLATION is not the physics: it
    underestimates C by up to ~45% near Kn~0.1 and yields a spurious
    sub-molecular dip / negative beta (see module docstring, gap3). Use
    tube_conductance() (Knudsen additive) instead."""
    w = molecular_weight(P, tube, gas)
    Cv = viscous_conductance(P, tube, gas)
    Cm = molecular_conductance(tube, gas)
    return (1.0 - w) * Cv + w * Cm


def tube_conductance(P, tube: Tube, gas: GasProperties):
    """Default tube conductance at chamber pressure P [m^3/s]: the physical
    Knudsen additive form. See knudsen_conductance for the formula and
    validity, and blend_conductance for the (inferior) interpolating option."""
    return knudsen_conductance(P, tube, gas)
