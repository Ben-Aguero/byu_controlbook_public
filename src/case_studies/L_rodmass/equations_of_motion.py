#%%

import sympy as sp
from IPython.display import Math, display

# ---------------------------------------------------------
# 0. SETUP: Define Time, Coordinates, and System Parameters
# ---------------------------------------------------------
t = sp.Symbol('t')

# GENERAL CONCEPT: Generalized Coordinates (q)
# Define the minimal set of independent coordinates needed to describe the system's position.
# - For a rotating system (like a pendulum), q is typically an angle (theta).
# - For a translating system (like a sliding mass), q is typically a position (x).
# If you have multiple degrees of freedom (e.g., a cart-pole), you define multiple functions.
theta = sp.Function('theta')(t)
theta_dot = sp.diff(theta, t)      # Velocity (q_dot)
theta_ddot = sp.diff(theta_dot, t) # Acceleration (q_ddot)

# Define system parameters as symbolic variables (masses, lengths, gravity, spring constants, etc.)
m, l, g, k1, k2, b, tau = sp.symbols('m l g k1 k2 b tau')

# ---------------------------------------------------------
# 1.1 KINETIC ENERGY (K)
# ---------------------------------------------------------
# GENERAL CONCEPT: Kinetic Energy represents the energy of motion.
# - Translational: K_trans = 1/2 * m * v^2  (v is the linear velocity of the center of mass)
# - Rotational:    K_rot = 1/2 * J * omega^2 (J is moment of inertia, omega is angular velocity)
# Total K = Sum of all translational and rotational kinetic energies in the system.

# For this specific system (a point mass at the end of a rod):
v = l * theta_dot  # Linear velocity mapped from angular velocity
K = sp.Rational(1, 2) * m * v**2

print("\n--- 1.1 Kinetic Energy ---")
display(Math(sp.latex(sp.Eq(sp.Symbol('K'), K))))

# ---------------------------------------------------------
# 1.2 POTENTIAL ENERGY (P)
# ---------------------------------------------------------
# GENERAL CONCEPT: Potential Energy is stored energy based on position/configuration.
# - Gravitational: P_grav = m * g * h (h is the vertical height relative to a chosen datum)
# - Elastic:       P_spring = 1/2 * k * x^2 (for standard linear springs)
# Total P = Sum of all potential energies in the system.

# For this specific system:
# Choosing the pivot as the y=0 datum, the mass is hanging below it at height h = l*sin(theta)
P_gravity = m * g * l * sp.sin(theta)
# The custom nonlinear spring potential defined in the prompt
P_spring = sp.Rational(1, 2) * k1 * theta**2 + sp.Rational(1, 4) * k2 * theta**4

P = P_gravity + P_spring

print("\n--- 1.2 Potential Energy ---")
display(Math(sp.latex(sp.Eq(sp.Symbol('P'), P))))
# ---------------------------------------------------------
# 1.3 LAGRANGIAN (L)
# ---------------------------------------------------------
# GENERAL CONCEPT: The Lagrangian summarizes the dynamics of the entire system.
# It is always defined as Kinetic Energy minus Potential Energy.
L = K - P

print("--- 1.3 Lagrangian (L) ---")
display(Math(sp.latex(sp.Eq(sp.Symbol('L'), sp.simplify(L)))))
print("\n")

# ---------------------------------------------------------
# 1.4 GENERALIZED FORCES (Q)
# ---------------------------------------------------------
# GENERAL CONCEPT: Generalized forces account for all non-conservative forces
# acting on the system that are NOT derived from a potential energy function.
# This includes:
# - External inputs (motors, applied torques, thrusters) -> Positive contribution
# - Dissipative forces (viscous damping, friction) -> Negative contribution
# Note: If your coordinate is an angle, Q must be in terms of torques. 
#       If your coordinate is a position, Q must be in terms of forces.

# For this specific system:
# tau = External input torque (+)
# b * theta_dot = Viscous damping torque opposing the angular velocity (-)
Q = tau - b * theta_dot

print("--- 1.4 Generalized Forces (Q) ---")
display(Math(sp.latex(sp.Eq(sp.Symbol('Q'), Q))))
print("\n")

# ---------------------------------------------------------
# 1.5 EQUATIONS OF MOTION (Euler-Lagrange)
# ---------------------------------------------------------
# GENERAL CONCEPT: The Euler-Lagrange equation generates the differential 
# equations of motion for each generalized coordinate (q_i).
#
# The Formula: d/dt( dL / d(q_dot) ) - dL / d(q) = Q
#
# Step 1: Differentiate L with respect to velocity (q_dot). This gives generalized momentum.
# Step 2: Take the total time derivative of the result from Step 1.
# Step 3: Differentiate L with respect to position (q).
# Step 4: Subtract Step 3 from Step 2, and set it equal to the generalized force Q.

# Step 1: dL / d(theta_dot)
dL_dtheta_dot = sp.diff(L, theta_dot)

# Step 2: d/dt ( dL / d(theta_dot) )
term1 = sp.diff(dL_dtheta_dot, t)

# Step 3: dL / d(theta)
term2 = sp.diff(L, theta)

# Step 4: Assemble EOM
EOM = sp.Eq(term1 - term2, Q)

print("--- 1.5 Equations of Motion ---")
display(Math(sp.latex(sp.Eq(sp.Symbol('EOM'), sp.simplify(EOM)))))
print("\n")
print("Simplify this by multiplying by -1 (note l looks like 1)")