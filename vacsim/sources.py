"""Gas sources: leak (constant) and outgassing (decaying).

Throughputs are in SI: Pa*m^3/s. The chamber balance adds these as inflow.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Outgassing:
    """Surface outgassing, empirical power-law decay.

        q(t)        = q_ref * (t_ref / t)^alpha     [Pa*m^3 / (s*m^2)]
        Q_outgas(t) = q(t) * area                   [Pa*m^3 / s]

    Fields (all SI):
        q_ref   specific outgassing rate AT t_ref [Pa*m^3/(s*m^2)]
        area    outgassing surface area           [m^2]
        alpha   decay exponent. ~1 for metals (desorbing water film, "1/t");
                ~0.5 for elastomers (bulk diffusion, "1/sqrt(t)").
                [Ref: O'Hanlon, "A User's Guide to Vacuum Technology", 3rd ed.,
                 ch. on outgassing; Redhead et al. Validity ~1-100 h.]
        t_ref   reference time for q_ref [s]. Tabulated values are almost
                always the 1-hour figure -> t_ref = 3600 s.
        t_floor numerical guard [s]. The t^-alpha law diverges as t->0; it is
                a mid-time asymptotic, unreliable below ~1 min. We clamp t to
                t_floor so Q is finite at start. This is numerics, not physics:
                pick t_floor small vs the timescales you care about.
    """

    q_ref: float
    area: float
    alpha: float
    t_ref: float = 3600.0
    t_floor: float = 1.0

    def throughput(self, t):
        """Outgassing throughput at time t [s] -> [Pa*m^3/s]. Scalar or array.
        For t < t_floor the value is held at its t_floor level (see above)."""
        t_eff = np.maximum(t, self.t_floor)
        return self.q_ref * self.area * (self.t_ref / t_eff) ** self.alpha
