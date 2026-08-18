"""Gas properties needed for conductance and mean free path.

Kept deliberately small: molar mass, viscosity, temperature. Everything else
(mean speed, mean free path) is derived from kinetic theory so we don't carry
redundant, possibly-inconsistent constants.
"""

from dataclasses import dataclass

import numpy as np

from .constants import R


@dataclass(frozen=True)
class GasProperties:
    """A single gas, treated as ideal, Maxwell-distributed, dilute.

    Fields (SI):
        M    molar mass [kg/mol]
        eta  dynamic viscosity [Pa*s]
        T    temperature [K]
    """

    M: float
    eta: float
    T: float

    def mean_speed(self):
        """Mean molecular speed v_bar = sqrt(8 R T / (pi M)) [m/s].
        Kinetic theory (Maxwell-Boltzmann). Ref: Chambers, "Modern Vacuum
        Physics", ch.1."""
        return np.sqrt(8.0 * R * self.T / (np.pi * self.M))

    def mean_free_path(self, P):
        """Mean free path lambda [m] at pressure P [Pa].

            lambda = (eta / P) * sqrt(pi R T / (2 M))

        Derived from kinetic theory viscosity eta = 0.5 * rho * v_bar * lambda,
        which ties MFP to the *measured* viscosity rather than to an assumed
        molecular diameter. For air at 20 C this gives lambda*P ~ 6.6e-3 Pa*m,
        the standard tabulated value. Valid for a dilute ideal gas.
        Ref: Chambers, "Modern Vacuum Physics"; Jousten (ed.), Handbook of
        Vacuum Technology."""
        return (self.eta / P) * np.sqrt(np.pi * R * self.T / (2.0 * self.M))


# Dry air at 20 C.
#   M   = 28.97e-3 kg/mol   (dry air, U.S. Standard Atmosphere / CRC Handbook)
#   eta = 1.82e-5  Pa*s     (air, 20 C, CRC Handbook; range ~1.81-1.83e-5)
AIR_20C = GasProperties(M=28.97e-3, eta=1.82e-5, T=293.15)
