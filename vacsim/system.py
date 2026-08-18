"""System definition: config-in-user-units -> SI dataclass.

You describe a vacuum system as a dict or a YAML file in mbar / L / L/s.
`SystemConfig.from_user_config` converts once, at the boundary, into an
immutable SI object the physics code consumes. Nothing downstream sees mbar.

SCOPE THROUGH STEP 2: bare pumpdown + ultimate pressure + realistic S(P) curve.
Fields for later steps (outgassing, leak, tube) are noted as extension points
but not implemented yet -- one build-step at a time so each stays reviewable.
"""

from dataclasses import dataclass, replace
from typing import Optional

from . import units
from .pump import PumpCurve
from .sources import Outgassing
from .conductance import Tube
from .gas import GasProperties, AIR_20C


@dataclass(frozen=True)
class SystemConfig:
    """A vacuum system, all SI units."""

    V: float                          # chamber volume [m^3]
    P0: float                         # initial pressure [Pa]
    P_ult: float = 0.0                # ultimate pressure [Pa]

    # Exactly one of these describes the pump:
    S: Optional[float] = None         # constant pump speed [m^3/s]  (step 1)
    pump_curve: Optional[PumpCurve] = None  # volumetric speed S_vol(P) (step 2)

    # Gas sources (step 3):
    Q_leak: float = 0.0               # constant leak throughput [Pa*m^3/s]
    outgassing: Optional[Outgassing] = None  # decaying surface outgassing

    # Connecting tube + gas (step 4). tube=None => no throttling (S_eff=S_pump).
    tube: Optional[Tube] = None
    gas: GasProperties = AIR_20C

    def __post_init__(self):
        if (self.S is None) == (self.pump_curve is None):
            raise ValueError("specify exactly one of S (constant) or pump_curve")

    @classmethod
    def from_user_config(cls, cfg: dict) -> "SystemConfig":
        """Build from a user dict in mbar / L / (L/s).

        Keys:
            volume_L        chamber volume            [L]          (required)
            P0_mbar         initial pressure          [mbar]       (required)
            P_ult_mbar      ultimate pressure         [mbar]       (optional, 0)

        Pump -- provide ONE of:
            pump_speed_Lps  constant volumetric speed [L/s]
            speed_curve     list of [P_mbar, S_Lps] points (volumetric S_vol)

        Gas sources (optional):
            leak_mbarLps    constant leak throughput [mbar*L/s]
            outgassing:     dict with
                q_ref_mbarLps_cm2  specific rate at t_ref [mbar*L/(s*cm^2)]
                alpha              decay exponent (~1 metal, ~0.5 elastomer)
                area_cm2           outgassing surface area [cm^2]
                t_ref_hours        reference time for q_ref [h]  (default 1.0)
                t_floor_s          divergence guard [s]          (default 1.0)

        Tube + gas (optional):
            tube:           dict with diameter_mm, length_mm
            temperature_C   gas temperature [C] (default 20; adjusts air props)
        """
        V = units.l_to_m3(cfg["volume_L"])
        P0 = units.mbar_to_pa(cfg["P0_mbar"])
        P_ult = units.mbar_to_pa(cfg.get("P_ult_mbar", 0.0))

        has_const = "pump_speed_Lps" in cfg
        has_curve = "speed_curve" in cfg
        if has_const == has_curve:
            raise ValueError(
                "config must give exactly one of 'pump_speed_Lps' or 'speed_curve'")

        if has_const:
            pump = dict(S=units.lps_to_m3ps(cfg["pump_speed_Lps"]))
        else:
            pts = cfg["speed_curve"]  # [[P_mbar, S_Lps], ...]
            P_pts = [units.mbar_to_pa(p) for p, _ in pts]
            S_pts = [units.lps_to_m3ps(s) for _, s in pts]
            pump = dict(pump_curve=PumpCurve(P_pts, S_pts))

        Q_leak = units.mbarls_to_pam3s(cfg.get("leak_mbarLps", 0.0))

        outg = None
        if "outgassing" in cfg:
            o = cfg["outgassing"]
            outg = Outgassing(
                q_ref=units.outgas_rate_to_si(o["q_ref_mbarLps_cm2"]),
                area=units.cm2_to_m2(o["area_cm2"]),
                alpha=o["alpha"],
                t_ref=o.get("t_ref_hours", 1.0) * 3600.0,
                t_floor=o.get("t_floor_s", 1.0),
            )

        gas = AIR_20C
        if "temperature_C" in cfg:
            gas = replace(AIR_20C, T=cfg["temperature_C"] + 273.15)

        tube = None
        if "tube" in cfg:
            tcfg = cfg["tube"]
            tube = Tube(d=tcfg["diameter_mm"] * 1e-3,
                        L=tcfg["length_mm"] * 1e-3)

        return cls(V=V, P0=P0, P_ult=P_ult, Q_leak=Q_leak, outgassing=outg,
                   tube=tube, gas=gas, **pump)

    @classmethod
    def from_yaml(cls, path: str) -> "SystemConfig":
        """Load a config from a YAML file (same schema as from_user_config)."""
        import yaml
        with open(path, "r") as f:
            cfg = yaml.safe_load(f)
        return cls.from_user_config(cfg)

    @property
    def tau(self) -> float:
        """Pumpdown time constant V/S [s]. Only meaningful for constant S with
        no sources (the step-1/step-2-constant-pump regime)."""
        if self.S is None:
            raise ValueError("tau is only defined for a constant-speed pump")
        return self.V / self.S
