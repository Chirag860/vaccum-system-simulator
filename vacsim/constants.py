"""Physical constants, SI units.

Every constant carries a source and a validity note. Rule for this project:
if a number is empirical (a fit coefficient, a material property), it lives
here or in the material tables with a citation — never inline in the physics.
"""

# CODATA 2018 recommended values (https://physics.nist.gov/cuu/Constants/).
# Exact by the 2019 SI redefinition.
K_B = 1.380649e-23          # Boltzmann constant [J/K]
N_A = 6.02214076e23         # Avogadro constant [1/mol]
R = 8.314462618             # Molar gas constant [J/(mol*K)] = K_B * N_A

# Reference conditions used for "standard" gas amounts and viscous-flow
# formulas later. 20 C is the usual vacuum-engineering reference temperature.
T_REF = 293.15              # Reference temperature [K] (20 C)

# Standard atmosphere, exact by definition (ISO 2533).
ATM_PA = 101325.0           # [Pa]
