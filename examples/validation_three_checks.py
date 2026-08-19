"""Three acceptance checks for the simulator.

  1. Analytic limit: no sources, constant S, no tube -> P must equal
     P0*exp(-S t/V) to within solver tolerance.
  2. Published order-of-magnitude: reproduce a published roughing pump-down
     time, and land in the right pressure DECADE at the right time for an
     unbaked stainless HV system using handbook outgassing coefficients.
  3. Crossover: pump-limited early, outgassing-limited late, with the pressure
     flattening hard at the transition. If the stacked gas-load terms don't
     show it, the outgassing term isn't doing anything.

Run:  python3 -m examples.validation_three_checks
"""

import os

import numpy as np

from vacsim import SystemConfig, run_pumpdown, units
from vacsim import analysis, diagnostics as dg, validation as val
from vacsim.sources import Outgassing

CFG = os.path.join(os.path.dirname(__file__), "configs")


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}\n       {detail}")
    return ok


# ---------------------------------------------------------------- check 1
def check_analytic():
    sys = SystemConfig(V=0.05, S=0.005, P0=1e5)      # tau = V/S = 10 s
    rtol = 1e-9                                       # solver relative tolerance
    t, P = run_pumpdown(sys, 10 * sys.tau, n_points=600, rtol=rtol)
    exact = sys.P0 * np.exp(-(sys.S / sys.V) * t)
    max_rel = np.max(np.abs(P - exact) / exact)
    return check("1. analytic limit  P = P0 exp(-St/V)",
                 max_rel < 10 * rtol,
                 f"max relative error {max_rel:.2e}  (solver rtol {rtol:.0e})")


# ---------------------------------------------------------------- check 2
def check_published():
    # (a) Leybold roughing example -- should hit the published time closely.
    sysL = SystemConfig.from_yaml(os.path.join(CFG, "leybold_example.yaml"))
    tL, PL = run_pumpdown(sysL, 12 * sysL.tau, n_points=8000)
    t01 = val.time_to_pressure(tL, PL, units.mbar_to_pa(0.1)) / 60.0  # min
    leybold_min = 18.5
    ok_a = 0.7 * leybold_min < t01 < 1.5 * leybold_min   # same decade / ~time

    # (b) Unbaked stainless HV system, handbook water-outgassing coefficient.
    #     Rule of thumb (O'Hanlon): such systems are water-limited around
    #     1e-6 mbar after ~1 h. Plug in V, S, area and check the DECADE.
    outg = Outgassing(q_ref=units.outgas_rate_to_si(2e-8),   # unbaked SS, 1 h
                      area=units.cm2_to_m2(8000.0), alpha=1.0)
    sysH = SystemConfig(V=0.05, S=0.25, P0=1e5, P_ult=1e-8, outgassing=outg)
    tH, PH = run_pumpdown(sysH, 10 * 3600.0, n_points=3000)
    p_1h = units.pa_to_mbar(PH[np.argmin(np.abs(tH - 3600.0))])
    ok_b = 1e-7 < p_1h < 1e-5                              # ~1e-6 decade

    return check("2. published order-of-magnitude",
                 ok_a and ok_b,
                 f"Leybold: {t01:.1f} min to 0.1 mbar (published ~{leybold_min}); "
                 f"unbaked-SS base at 1 h: {p_1h:.1e} mbar (handbook ~1e-6)")


# ---------------------------------------------------------------- check 3
def check_crossover():
    # Canonical full-system config (outgassing + leak + tube).
    sys = SystemConfig.from_yaml(os.path.join(CFG, "chamber_with_tube.yaml"))
    t, P = run_pumpdown(sys, 8 * 3600.0, n_points=3000)
    b = analysis.breakdown(sys, t, P)

    x = analysis.pumping_limited_end(t, b["pumping"], b["total_source"])
    # slope steepens->flattens: measure well inside each regime.
    s = dg.loglog_slope(t, P)
    i_early = np.argmin(np.abs(t - 60.0))       # pump-limited phase
    i_late = np.argmin(np.abs(t - 3600.0))      # outgassing tail
    slope_early, slope_late = s[i_early], s[i_late]

    # outgassing must actually be the dominant gas load in the tail
    out_frac_late = (b["outgassing"][i_late] / b["total_source"][i_late])

    ok = (x is not None and slope_early < -2.0 and slope_late > -1.3
          and out_frac_late > 0.5)
    return check("3. crossover pump-limited -> outgassing-limited",
                 ok,
                 f"transition at t={x:.0f}s; slope {slope_early:+.1f} (early) "
                 f"-> {slope_late:+.2f} (late, flattened); "
                 f"outgassing = {out_frac_late*100:.0f}% of tail gas load")


if __name__ == "__main__":
    results = [check_analytic(), check_published(), check_crossover()]
    print(f"\n{sum(results)}/3 checks passed.")
