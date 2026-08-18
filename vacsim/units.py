"""Unit conversion layer -- the ONLY place non-SI numbers are allowed.

Internally the whole simulator is SI:
    pressure   Pa
    volume     m^3
    speed S    m^3/s
    throughput Q   Pa*m^3/s
    conductance C  m^3/s
    time       s
    length     m
    area       m^2

You (the user) think in mbar, litres, and L/s. Convert at the boundary with
these helpers, never by sprinkling magic numbers through the physics.

Conversion factors are exact by definition:
    1 mbar = 100 Pa            (1 bar = 1e5 Pa, SI)
    1 L    = 1e-3 m^3
    1 L/s  = 1e-3 m^3/s
    1 mbar*L/s = (100 Pa)*(1e-3 m^3)/s = 0.1 Pa*m^3/s   <- throughput unit
"""

PA_PER_MBAR = 100.0
M3_PER_L = 1.0e-3
# Throughput: mbar*L/s -> Pa*m^3/s
PAM3S_PER_MBARLS = PA_PER_MBAR * M3_PER_L  # = 0.1


# --- pressure ---
def mbar_to_pa(p_mbar):
    return p_mbar * PA_PER_MBAR


def pa_to_mbar(p_pa):
    return p_pa / PA_PER_MBAR


# --- volume ---
def l_to_m3(v_l):
    return v_l * M3_PER_L


def m3_to_l(v_m3):
    return v_m3 / M3_PER_L


# --- pumping speed / conductance (both are volumetric flow) ---
def lps_to_m3ps(s_lps):
    return s_lps * M3_PER_L


def m3ps_to_lps(s_m3ps):
    return s_m3ps / M3_PER_L


# --- throughput (gas load) ---
def mbarls_to_pam3s(q_mbarls):
    return q_mbarls * PAM3S_PER_MBARLS


def pam3s_to_mbarls(q_pam3s):
    return q_pam3s / PAM3S_PER_MBARLS


# --- area ---
M2_PER_CM2 = 1.0e-4  # (1 cm)^2 = (1e-2 m)^2


def cm2_to_m2(a_cm2):
    return a_cm2 * M2_PER_CM2


def m2_to_cm2(a_m2):
    return a_m2 / M2_PER_CM2


# --- specific outgassing rate: mbar*L/(s*cm^2) -> Pa*m^3/(s*m^2) ---
# factor = (Pa*m^3/s per mbar*L/s) / (m^2 per cm^2) = 0.1 / 1e-4 = 1e3
OUTGAS_SI_PER_MBARLS_CM2 = PAM3S_PER_MBARLS / M2_PER_CM2  # = 1000.0


def outgas_rate_to_si(q_mbarls_cm2):
    return q_mbarls_cm2 * OUTGAS_SI_PER_MBARLS_CM2


def outgas_rate_to_user(q_si):
    return q_si / OUTGAS_SI_PER_MBARLS_CM2

