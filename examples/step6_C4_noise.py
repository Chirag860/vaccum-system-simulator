"""Step 6 C4: gauge noise and sampling vs the classifier.

Gauge model:
  P_meas = C * P_true * exp(sigma * N(0,1))
  - C     : multiplicative CALIBRATION offset (constant). In log-space a constant
            shift -> does NOT change the slope. Harmless.
  - sigma : LOG-NORMAL scatter. Adds Gaussian noise to ln P -> corrupts the
            slope fit. This is the threat.

Run:  python3 -m examples.step6_C4_noise
"""

import numpy as np

from vacsim import SystemConfig, run_pumpdown, units
from vacsim import diagnostics as dg
from vacsim.sources import Outgassing

V, S, P_ULT, T_REF = 0.05, 0.05, units.mbar_to_pa(1e-9), 3600.0
RNG = np.random.default_rng(0)


def clean_curve(sys, t_end, n=8000):
    return run_pumpdown(sys, t_end, n_points=n)


def sample_noisy(t_dense, P_dense, dt, sigma, cal, rng):
    """Resample onto a fixed-dt (linear-time) grid and apply gauge noise."""
    tg = np.arange(dt, t_dense[-1] + dt, dt)
    Pg = np.interp(tg, t_dense, P_dense)
    Pg = cal * Pg * np.exp(sigma * rng.standard_normal(Pg.shape))
    return tg, Pg


outg = Outgassing(units.outgas_rate_to_si(3e-8), units.cm2_to_m2(8000.0), 1.0)
sys_og = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ULT, outgassing=outg)   # f_out=1
sys_lk = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ULT, Q_leak=outg.throughput(T_REF))  # f_out=0
tO, PO = clean_curve(sys_og, 4 * T_REF)
tL, PL = clean_curve(sys_lk, 4 * T_REF)

# ---- A: calibration offset does not move the slope ----
print("=== A: calibration offset (constant) vs log-normal scatter ===")
tg, Pg = sample_noisy(tO, PO, dt=2.0, sigma=0.0, cal=0.7, rng=RNG)
r = dg.classify(tg, Pg, V=V, S_eff=S, alpha=1.0)
print(f"  cal x0.7, sigma=0 : slope={r.slope:+.3f} f_out={r.f_out:.3f}  "
      f"(unchanged -> calibration is harmless)")

# ---- B: sigma sweep, averaged over seeds ----
print("\n=== B: log-normal sigma sweep (dt=2s; 40 seeds; f_out true = 1.0 / 0.0) ===")
print(f"{'sigma':>6} | {'og f_out':>9} {'og RMSerr':>10} {'og R2':>7} {'%bail':>6} | "
      f"{'leak f_out':>10} {'leak reg':>12}")
sig_rows = []
for sigma in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
    fO, r2O, fL, nbail, leak_bad = [], [], [], 0, 0
    for s in range(40):
        rng = np.random.default_rng(100 + s)
        tg, Pg = sample_noisy(tO, PO, 2.0, sigma, 1.0, rng)
        rO = dg.classify(tg, Pg, V=V, S_eff=S, alpha=1.0)
        fO.append(rO.f_out); r2O.append(rO.slope_r2)
        if not rO.valid:
            nbail += 1
        tg2, Pg2 = sample_noisy(tL, PL, 2.0, sigma, 1.0, rng)
        rL = dg.classify(tg2, Pg2, V=V, S_eff=S, alpha=1.0)
        fL.append(rL.f_out)
        if rL.regime not in ("leak-limited", "insufficient data"):
            leak_bad += 1
    fO = np.array(fO); fL = np.array(fL)
    rms = np.sqrt(np.mean((fO - 1.0) ** 2))
    sig_rows.append((sigma, fO.mean(), rms, np.mean(r2O), fL.mean()))
    leak_reg = "leak" if leak_bad == 0 else f"{leak_bad}/40 wrong"
    print(f"{sigma:>6.2f} | {fO.mean():>9.3f} {rms:>10.3f} {np.mean(r2O):>7.3f} "
          f"{nbail/40*100:>5.0f}% | {fL.mean():>10.3f} {leak_reg:>12}")

# ---- D: R2 threshold from the sweep (where does RMS error cross 0.15?) ----
print("\n=== D: R2 bail threshold (justified from the sweep) ===")
arr = np.array(sig_rows)
# interpolate the R2 at which og RMS error = 0.15
order = np.argsort(arr[:, 2])
r2_at_015 = np.interp(0.15, arr[order, 2], arr[order, 3])
print(f"  og RMS f_out error reaches 0.15 at R2 ~ {r2_at_015:.2f}")
print(f"  -> bail to 'insufficient data' when a non-flat tail has R2 below ~{r2_at_015:.2f}")

# ---- C: sampling interval sweep at fixed sigma ----
print("\n=== C: sampling interval (dt) at sigma=0.1, 40 seeds, outgassing ===")
print(f"{'dt [s]':>7} {'~pts in fit win':>16} {'f_out':>8} {'med|err|':>9} {'R2':>7}")
for dt in (1.0, 5.0, 20.0, 60.0, 200.0):
    fO, r2O, npts = [], [], []
    for s in range(40):
        rng = np.random.default_rng(200 + s)
        tg, Pg = sample_noisy(tO, PO, dt, 0.1, 1.0, rng)
        r = dg.classify(tg, Pg, V=V, S_eff=S, alpha=1.0)
        fO.append(r.f_out); r2O.append(r.slope_r2)
        idx = dg._fit_window(tg[tg > 0], Pg[tg > 0]); npts.append(idx.size)
    fO = np.array(fO)
    print(f"{dt:>7.0f} {np.mean(npts):>16.0f} {fO.mean():>8.3f} "
          f"{np.median(np.abs(fO-1)):>9.3f} {np.mean(r2O):>7.3f}")

# ---- E: window width optimum vs noise (mixed system, has bias) ----
print("\n=== E: fit-window width -- noise averaging vs windowing bias ===")
from vacsim.sources import MultiOutgassing
metal = Outgassing(units.outgas_rate_to_si(3e-8), units.cm2_to_m2(8000.0), 1.0)
elast = Outgassing(units.outgas_rate_to_si(3e-7), units.cm2_to_m2(2000.0), 0.5)
sysX = SystemConfig(V=V, S=S, P0=1e5, P_ult=P_ULT, outgassing=MultiOutgassing((metal, elast)))
tX, PX = clean_curve(sysX, 100 * T_REF, n=12000)
print("(slope error vs the clean local slope; median|err| over 30 seeds)")
print(f"{'width[dec]':>10} | {'sigma=0.05':>12} | {'sigma=0.15':>12}")
for width in (0.3, 0.5, 0.7, 1.0, 1.5):
    errs = {}
    for sigma in (0.05, 0.15):
        es = []
        for s in range(30):
            rng = np.random.default_rng(300 + s)
            tg, Pg = sample_noisy(tX, PX, 20.0, sigma, 1.0, rng)
            pos = tg > 0
            idx = dg._fit_window(tg[pos], Pg[pos], fit_decades=width)
            sl, _ = dg._fit_slope(tg[pos][idx], Pg[pos][idx])
            trep = np.exp(np.mean(np.log(tg[pos][idx])))
            j = int(np.argmin(np.abs(tX - trep)))
            true_sl = dg.loglog_slope(tX, PX)[j]
            es.append(abs(sl - true_sl))
        errs[sigma] = float(np.median(es))          # robust to occasional blowups
    star05 = "  <- best" if False else ""
    print(f"{width:>10.1f} | {errs[0.05]:>12.3f} | {errs[0.15]:>12.3f}")

# ---- F: sigma needed to detect the C3 mixed-alpha curvature (~0.06/window) ----
print("\n=== F: detecting the C3 mixed-alpha curvature (~0.06 slope over a window) ===")
# slope error ~ 2.15 * sigma / sqrt(N).  Need 3-sigma < 0.06 -> slope_err < 0.02.
for N in (50, 200, 1000):
    sig_max = 0.02 * np.sqrt(N) / 2.15
    print(f"  N={N:>4} pts in window: need sigma < {sig_max:.3f} "
          f"({sig_max*100:.1f}% log-normal) to resolve 0.06 at 3-sigma")
print("  real gauges: capacitance manometer ~0.5-1%, good ion gauge ~2-5% "
      "(relative) -> can reach it; Pirani ~10-30% -> cannot.")
