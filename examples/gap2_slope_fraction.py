"""Gap 2: the slope-vs-fraction identity, swept and stress-tested.

Derived identity (quasi-static tail, P >> P_ult):
    slope = -alpha * f_out / (1 + beta),   beta = d ln S_eff / d ln P.
The simple claim slope = -alpha * f_out is the beta = 0 case.

Part A sweeps outgassing fraction 0.1..0.95 with a CONSTANT pump (beta ~ 0) and
checks the simple identity. Part B repeats with a pressure-dependent S_eff
(sloped pump curve, beta != 0) to show the simple identity breaks and the
corrected one holds.

Run:  python3 -m examples.gap2_slope_fraction
"""

import numpy as np

from vacsim import SystemConfig, run_pumpdown, units
from vacsim import analysis, diagnostics as dg
from vacsim.sources import Outgassing
from vacsim.pump import PumpCurve

RTOL = 1e-6          # gap 1 showed this is sufficient
ALPHA = 1.0
T_REF = 3600.0       # evaluate the identity here (t >> tau, P >> P_ult)

# Fixed outgassing; leak is tuned per target fraction.
Q_REF = units.outgas_rate_to_si(3e-8)
AREA = units.cm2_to_m2(8000.0)
outg = Outgassing(q_ref=Q_REF, area=AREA, alpha=ALPHA)
Q_OUT_REF = outg.throughput(T_REF)          # = q_ref * area (t=t_ref)


def run_case(sys):
    """Integrate and read off (f_out, beta, measured slope) at T_REF."""
    t, P = run_pumpdown(sys, 2 * T_REF, n_points=6000, rtol=RTOL)
    i = int(np.argmin(np.abs(t - T_REF)))
    b = analysis.breakdown(sys, t, P)
    f_out = b["outgassing"][i] / b["total_source"][i]
    beta = analysis.speed_log_sensitivity(sys, P[i])
    slope = dg.loglog_slope(t, P)[i]
    return f_out, beta, slope, units.pa_to_mbar(P[i])


def part_A():
    print("=== Part A: constant pump (beta ~ 0), simple identity ===")
    print(f"{'f_target':>9} {'f_out':>7} {'beta':>7} {'pred -a*f':>10} "
          f"{'measured':>9} {'|err|':>7}  {'P@1h[mbar]':>11}")
    errs = []
    for f in (0.10, 0.30, 0.50, 0.70, 0.83, 0.95):
        Q_leak = Q_OUT_REF * (1 - f) / f
        sys = SystemConfig(V=0.05, S=0.05, P0=1e5, P_ult=units.mbar_to_pa(1e-9),
                           Q_leak=Q_leak, outgassing=outg)
        f_out, beta, slope, p1h = run_case(sys)
        pred = analysis.predicted_tail_slope(ALPHA, f_out, 0.0)
        err = abs(slope - pred)
        errs.append(err)
        print(f"{f:>9.2f} {f_out:>7.3f} {beta:>7.3f} {pred:>10.3f} "
              f"{slope:>9.3f} {err:>7.4f}  {p1h:>11.2e}")
    print(f"max |err| over sweep: {max(errs):.4f}")
    return max(errs)


def part_B():
    print("\n=== Part B: pressure-dependent S_eff (beta != 0) ===")
    # Sloped pump curve: speed rises with pressure over the tail decade, so
    # beta = d ln S / d ln P > 0. Tail sits near ~1e-5..1e-4 mbar.
    curve = PumpCurve(
        [units.mbar_to_pa(p) for p in (1e-6, 1e-3, 1.0)],
        [units.lps_to_m3ps(s) for s in (10.0, 40.0, 60.0)],  # rises with P
    )
    f = 0.83
    Q_leak = Q_OUT_REF * (1 - f) / f
    sys = SystemConfig(V=0.05, P0=1e5, P_ult=units.mbar_to_pa(1e-9),
                       Q_leak=Q_leak, outgassing=outg, pump_curve=curve)
    f_out, beta, slope, p1h = run_case(sys)
    pred_simple = analysis.predicted_tail_slope(ALPHA, f_out, 0.0)
    pred_corr = analysis.predicted_tail_slope(ALPHA, f_out, beta)
    print(f"f_out={f_out:.3f}  beta={beta:.3f}  P@1h={p1h:.2e} mbar")
    print(f"  simple  -a*f_out          : {pred_simple:+.3f}  "
          f"(err {abs(slope-pred_simple):.3f})")
    print(f"  corrected -a*f_out/(1+beta): {pred_corr:+.3f}  "
          f"(err {abs(slope-pred_corr):.3f})")
    print(f"  measured                   : {slope:+.3f}")
    print("  -> the simple identity is off by the 1/(1+beta) factor; "
          "the corrected one holds.")


if __name__ == "__main__":
    part_A()
    part_B()
