"""vacsim -- a lumped-parameter vacuum pumpdown simulator.

Build order (each step reviewed before the next):
    1. bare pumpdown, constant S, verified vs P(t)=P0*exp(-S t/V)   <-- HERE
    2. ultimate pressure + realistic S(P) curve
    3. outgassing + leaks
    4. tube conductance with flow-regime switching
    5. plotting (log-P vs t, stacked gas-load contributions)
    6. diagnostics (leak- vs outgassing-limited from the curve shape)
"""

from .system import SystemConfig
from .solver import run_pumpdown, integrate_pumpdown
from .pump import PumpCurve
from .sources import Outgassing
from .conductance import Tube
from .gas import GasProperties, AIR_20C

__all__ = ["SystemConfig", "run_pumpdown", "integrate_pumpdown",
           "PumpCurve", "Outgassing", "Tube", "GasProperties", "AIR_20C"]
