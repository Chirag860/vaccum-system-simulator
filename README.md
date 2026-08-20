# vacsim — a vacuum pumpdown simulator

Simulate **pressure vs time** for a user-defined vacuum system — chamber +
connecting tube + pump — with pressure-dependent pump speed, ultimate pressure,
leaks, surface outgassing, and flow-regime-dependent tube conductance. Produces
pumpdown curves you can compare against published data, and diagnoses whether a
system is **leak-limited** or **outgassing-limited** from the shape of its curve
— and, just as importantly, says [exactly where curve shape runs out and which
bench measurement you need past it](#diagnosing-leak-vs-outgassing--and-where-curve-shape-runs-out).

Pure Python (`numpy` / `scipy` / `matplotlib`). SI units internally, with a
conversion layer at the boundary so you think in **mbar** and **L/s**.
Config-driven (dict or YAML). Every empirical constant is cited in-code with its
validity range. 84 tests check limiting cases, conservation, published
benchmarks, and the diagnostic's own failure modes — not just that the code runs.

## The physics

The core is a lumped, isothermal, single-species gas balance on the chamber:

```
V · dP/dt = −S_eff·(P − P_ult) + Q_total
```

| term | meaning |
|------|---------|
| `V` | chamber volume |
| `P_ult` | pump ultimate pressure (net pumping stops here) |
| `S_eff` | effective speed the chamber sees — pump in **series** with the tube: `1/S_eff = 1/S_pump(P) + 1/C(P)` |
| `Q_total` | gas load = constant **leak** + decaying **outgassing** `q(t) = q_ref·(t_ref/t)^α` (α≈1 metals, ≈0.5 elastomers) |

**Where the model is valid / where it isn't:** lumped (one pressure for the
whole chamber), isothermal, single effective gas, rigid volume. It breaks in the
first violent moments near atmosphere, where chamber pressure gradients matter,
and it can't resolve species-specific pumping (H₂O vs H₂). See the derivation
and full assumption table in `vacsim/physics.py`.

**Flow regimes.** Tube conductance switches with the Knudsen number `Kn = λ/d`:
viscous (`C ∝ d⁴·P`), molecular (`C ∝ d³`, pressure-independent), and a smooth
blend across the transition — see `vacsim/conductance.py`.

**Numerics.** Pressure spans 6+ decades and the system is stiff (fast pumping
eigenvalue `S/V` riding on a slow outgassing tail), so integration is in
**log-space** with **LSODA** (auto stiff/non-stiff switching). The choice is
*measured*, not assumed — a test shows RK45 costs >5× the RHS evaluations.

### Tail-slope identity (and when it fails)

In the outgassing-limited tail the log-log slope of `P(t)` is set by the
outgassing fraction of the gas load. Starting from the quasi-static balance
`S_eff(P)·(P − P_ult) = Q_out(t) + Q_leak` with `Q_out ∝ t^−α`:

```
d ln P / d ln t  =  −α · f_out / (1 + β)
     f_out = Q_out / (Q_out + Q_leak)          (outgassing fraction of gas load)
     β     = d ln S_eff / d ln P               (pressure-sensitivity of speed)
```

The commonly quoted form `slope = −α·f_out` is the **β = 0** special case. It
holds to ~1e-4 in simulation, but only under three assumptions — **it fails
when:**

1. **`β ≠ 0`** — `S_eff` varies with pressure (pump-curve rolloff, or a tube in
   viscous flow where `C ∝ P` gives `β ≈ +1`, halving the slope; transitional
   flow gives intermediate `β`). Use the `1/(1+β)` correction above.
2. **`P` approaches `P_ult`** — the constant floor dilutes the slope by
   `(P − P_ult)/P`, flattening it below the prediction.
3. **Near the crossover** — the quasi-static approximation needs `t ≫ V/S_eff`;
   close to the pump→outgassing transition the chamber storage term matters.

Verified across `f_out = 0.1…0.95` and a `β ≠ 0` case in
`tests/test_gap2_slope_identity.py`.

### Conductance across flow regimes (and why the default is what it is)

Tube conductance switches with the Knudsen number `Kn = λ/d`: viscous
(`C ∝ d⁴·P`), molecular (`C ∝ d³`, pressure-independent), and a transition
between. The **default** model (`tube_conductance`) is the **physical Knudsen
additive form**:

```
C = C_visc(P) + Z(P)·C_mol,   Z = (1 + 2.507·r/λ)/(1 + 3.095·r/λ),  r = d/2
```

which **adds** the two transport mechanisms (coefficients: Knudsen, *Ann. Phys.*
**28**, 75 (1909); reproduced in Roth and O'Hanlon — valid for a long round
tube, `L/d ≳ 50`, single gas, near room temperature).

**Interpolation vs addition — a finding worth stating.** An earlier version
*interpolated* the asymptotes, `C = (1−w)·C_visc + w·C_mol` (still available as
`blend_conductance`). That is not the physics: near mid-transition it takes
~half of each, while the physical form keeps ~full viscous **plus**
~0.8×molecular. Measured against the Knudsen form, the interpolating blend
**underestimates C by up to 45.5% at Kn ≈ 0.08** (an earlier note called this
"~20%" — that was wrong, now corrected), and it produces a **spurious ~20%
sub-molecular dip** in `S_eff` and a **spurious negative β ≈ −0.17** in the
transition. Because β sets the outgassing tail slope (the diagnostic above),
that error is physical, not cosmetic — so the additive form is the default.

The Knudsen default keeps only the **real, shallow Knudsen minimum** (~4.7% dip
near `Kn ≈ 1`, matching the literature), with `β` bounded at ≈ −0.02. Both forms
agree at the asymptotes, so base pressure and roughing endpoints are unaffected;
only timing *through* the transition band differs. Quantified and
regression-tested in `tests/test_gap3_conductance.py`; see `examples/gap3_conductance.png`.

## Install

```bash
pip install -r requirements.txt
```

## Usage

Define a system as a dict (user units — mbar, L, L/s) or a YAML file:

```python
from vacsim import SystemConfig, run_pumpdown
from vacsim import units

sys = SystemConfig.from_user_config({
    "volume_L": 50.0,
    "P0_mbar": 1000.0,
    "P_ult_mbar": 1e-6,
    "pump_speed_Lps": 5.0,
    "leak_mbarLps": 5e-5,
    "outgassing": {"q_ref_mbarLps_cm2": 3e-8, "alpha": 1.0, "area_cm2": 8000.0},
    "tube": {"diameter_mm": 40.0, "length_mm": 500.0},
})

t, P = run_pumpdown(sys, t_end=8 * 3600.0)   # seconds
print(units.pa_to_mbar(P[-1]), "mbar")
```

Or from YAML:

```python
sys = SystemConfig.from_yaml("examples/configs/chamber_with_tube.yaml")
```

Diagnose the limiting mechanism from a curve:

```python
from vacsim import diagnostics as dg
d = dg.diagnose(t, P, sys=sys)
print(d.report())   # tail slope, est. alpha, leak back-out, ...
```

## Examples

Each build step has a runnable demo (writes a PNG next to itself):

```bash
python3 -m examples.step1_bare_pumpdown     # analytic check: P = P0 exp(-St/V)
python3 -m examples.step2_pump_curve        # ultimate pressure + S(P) curve
python3 -m examples.step3_sources           # leak + outgassing, term dominance
python3 -m examples.step4_conductance       # tube conductance across regimes
python3 -m examples.step5_plots             # full pumpdown overview figure
python3 -m examples.step6_diagnose          # leak- vs outgassing-limited
python3 -m examples.step7_validation        # validation vs published data
```

Pumpdown overview (`step5`):

![overview](examples/step5_overview.png)

Rate-of-rise — the bench test that separates a leak (straight) from outgassing
(concave), from `step6`:

![rate of rise](examples/step6_rate_of_rise.png)

## Validation

`python3 -m examples.step7_validation` checks the simulator against published
data and methods:

- **Leybold** [pump-down worked example](https://www.leybold.com/en-us/knowledge/vacuum-fundamentals/vacuum-generation/calculating-pump-down-time):
  reproduces `τ = V/S = 120 s`; the full numerical pipeline matches the
  published closed-form pump-down time `t = (V/S)·ln[(p₀−p_ult)/(p−p_ult)]` to
  **0.000%** over 5 decades; time to 0.1 mbar = 19.1 min vs Leybold's ~18.5 min.
- **O'Hanlon** molecular conductance `C = 12.1·d³/L` L/s — matched to <2%.
- Air mean-free-path `λ·P = 6.6×10⁻³ Pa·m` — matched to <1%.

![validation](examples/step7_validation.png)

`vacsim.validation.ReferenceData` accepts digitized experimental `(t, P)` points
for validating the outgassing-limited tail against a real measured curve.

## Diagnosing leak vs outgassing — and where curve shape runs out

`vacsim.diagnostics.classify(t, P, V, S_eff, alpha, beta, P_ult)` reads the
limiting mechanism off a pumpdown curve: **leak-limited / outgassing-limited /
mixed**, with an estimated split and an explicit confidence/validity flag. It
inverts the tail-slope identity, `f_out = −slope·(1+β)/α`. `classify_system(sys,
t, P)` computes `β` and `S_eff` from the model instead of assuming them.

**How far curve shape takes you** (all measured, not asserted — see `examples/step6_*`):

- With `β` known (from your pump curve + tube geometry), f_out is accurate to
  **±0.06** across the whole 0–1 range.
- A leak is **noise-robust** — it stays correctly classified through 50%
  log-normal gauge scatter; only a *log-normal* gauge error corrupts the slope,
  a constant **calibration offset is invisible** to it.
- The classifier **refuses to guess**: it bails to *insufficient data* when
  sampled during the dive (`t` not ≫ `τ`), near `P_ult`, or when noise drops the
  slope-fit `R² < 0.25`; and it never returns *high confidence before the
  estimate is accurate*.
- Minimum record length is ~**50 τ** for a reliable current-mechanism read
  (`τ = V/S_eff`); fully resolving a *mixed* split needs the leak/outgassing
  crossover time — potentially thousands of τ.

**Where curve shape provably runs out — three degeneracies this project found.**
A pumpdown curve is a single scalar vs time; some distinctions are simply not in
it, at any precision:

| degeneracy | why curve shape can't resolve it | breaks it | resolves or bounds |
|---|---|---|---|
| **α · f_out product** (C3.2) | `α` and `f_out` enter the slope *only* as their product; every `(α, f_out)` on `α·f_out = const` gives the identical slope | **RGA** — partial pressures give the composition (water vs N₂/Ar) = f_out directly, no slope inversion | **fully resolves** |
| **mixed α** (C3.3–4) | metal + elastomer sum to a curved tail whose bend is degenerate with leak+outgassing; a leak-free mix reads f_out 0.54→1.0 depending on assumed α | **RGA** — separates the surface populations by species (H₂/H₂O vs hydrocarbons) | **resolves the attribution**; α per species still assumed |
| **P_ult vs leak floor** (C5) | a pump at ultimate and a leak floor at the same pressure are *identical flat shapes* (both slope 0) | **rate-of-rise** — valve off: a leak rises linearly, the pump floor does not | **fully resolves** |
| **small leak under outgassing** (C2) | a leak whose floor is below the current pressure is buried and invisible | **rate-of-rise** (valve off → the buried leak accumulates as a linear term), **He leak detection** (tracer, active) | **bounds** (RoR upper-bound tightens with duration); He **localizes** |

The rate-of-rise row in one figure — the C5 pair (a pump at ultimate and a
chamber with a leak) have *identical* flat pumpdown curves (left), yet valving
the pump off separates them instantly: the leak rises linearly, the pump floor
does not (right):

![rate-of-rise breaks the degeneracy](examples/step6_partD_techniques.png)

**What each technique injects that a passive curve cannot contain:**

- **Rate-of-rise** (`vacsim.diagnostics.rate_of_rise` / `analyze_rate_of_rise`)
  changes the **boundary condition**: valve the pump off and the leak rises
  *linearly forever* while outgassing rises and *saturates* (the surface
  depletes and re-adsorption balances). Separation is by **time signature under
  isolation**, not by a fitted slope — which is exactly why it breaks the
  P_ult-vs-leak and buried-leak degeneracies the pumpdown curve can't. It
  **bounds** the leak (residual outgassing inflates the apparent linear term;
  the bound tightens the longer you hold).
- **RGA** injects **composition** — orthogonal information the scalar `P(t)`
  contains none of. An air leak shows N₂ and Ar in the atmospheric 84:1 ratio;
  outgassing shows water and hydrogen. It measures f_out *directly* and fixes
  the surface/species that the α·f_out and mixed-α degeneracies leave free.
- **Helium leak detection** injects a **tracer**: an *active* probe rather than
  a passive observation, and it **localizes** the leak (spray He, watch the
  signal) rather than only quantifying it.

*(A fourth entanglement, `β` vs `f_out`, is not in this table because it needs no
new instrument: `β` is computed from the pump `S(P)` curve and tube geometry the
builder already has — `classify_system` does it. When `β` is left unknown,
`classify` reports the f_out **band** `[f0, min(1, 2·f0)]` for `β ∈ [0, 1]`, the
viscous-flow ceiling.)*

The honest boundary is the contribution: this is a diagnostic built from curve
shape alone, it says exactly how far that goes, and it names the measurement you
need past that point.

## Project layout

```
vacsim/
  units, constants, gas        # SI boundary + cited physical constants
  pump, sources, conductance   # S(P) curve, leak + outgassing, tube C(P)
  system                       # dict/YAML -> immutable SI config
  physics, solver              # core ODE + LSODA / log-space integration
  analysis, plotting           # throughput breakdown + figures
  diagnostics, validation      # leak/outgassing diagnosis + published checks
examples/                      # runnable demos, YAML configs, output PNGs
tests/                         # 53 tests (analytic, conservation, benchmarks)
```

## Tests

```bash
python3 -m pytest -q
```

## References

- N. Harris, *Modern Vacuum Practice*; A. Chambers, *Modern Vacuum Physics*.
- J. F. O'Hanlon, *A User's Guide to Vacuum Technology*, 3rd ed.
- Leybold, *Fundamentals of Vacuum Technology* / "How to calculate pump-down time".
