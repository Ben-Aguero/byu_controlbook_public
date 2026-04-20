# %%

"""
Practice Final Exam - Part 2: Equilibrium Verification
Rod-Mass System

This script verifies that the equilibrium torque holds the system at rest.
Students implement dynamics in dynamics.py, then run this to verify.
"""
# 3rd-party
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from IPython.display import Math, display

# local (controlbook)
from case_studies import common, L_rodmass



# Instantiate system and controller
system = L_rodmass.Dynamics(alpha=0.0)  # no parameter uncertainty
reference = common.SignalGenerator(amplitude=0.0)  # zero reference

# TODO: define the controller to use here (if you defined an equilibrium 
# controller, use it here to verify equilibrium): 
class EquilibriumController:
    def __init__(self, theta_e=0.0):
        self.theta_e = theta_e
        
        # Calculate tau_e based on the equilibrium equation for THIS specific system.
        # From Part 1 EOM: m*l^2*theta_ddot - m*g*l*cos(theta) + k1*theta + k2*theta^3 = tau - b*theta_dot
        # Setting derivatives to 0 gives: tau_e = -m*g*l*cos(theta_e) + k1*theta_e + k2*theta_e^3
        
        m = L_rodmass.params.m
        g = L_rodmass.params.g
        ell = L_rodmass.params.ell
        k1 = L_rodmass.params.k1
        k2 = L_rodmass.params.k2
        
        # SYSTEM-SPECIFIC EDIT: Update this line for new systems 
        # I got this one by taking the EOM from the code, setting derivatives to zero, and solving for tau.
        self.tau_e = m * g * ell * np.cos(theta_e) + k1 * theta_e + k2 * (theta_e**3)

    def update_with_measurement(self, r, y):
        theta = y[0]
        theta_ref = r[0]

        xhat = np.array([theta, 0])  # state estimate is just the angle measurement for this simple controller
        u = np.array([self.tau_e])  # always apply the equilibrium torque
        
        return u, xhat

# From Ben - reminder to set x_eq = np.zeros(1) and u_eq = np.array([tau_eq]) in params.py (np.zeros(x) where x it the dimension of the state or input)
# u_eq means how much force/torque is needed to hold it at equilibrium?

controller = EquilibriumController(theta_e=0.0)  # zero input (open-loop) for equilibrium verification

# Run simulation
time, x_hist, u_hist, r_hist, xhat_hist, *_ = common.run_simulation(
    system,
    [reference],
    controller,
    controller_input="measurement",
    t_final=5.0,
    dt=L_rodmass.params.ts
)

# Print verification results
# you can print values here that you need for the final exam. 

# Visualize results
# viz = L_rodmass.Visualizer(time, x_hist, u_hist, r_hist, xhat_hist)
# viz.plot()
# viz.animate()


# Parts 2.3, 2.4, and 2.5
# --- Assuming t, theta, theta_dot, theta_ddot, m, l, g, k1, k2, b, tau are already defined ---
tau, b, m, g, l, k1, k2 = sp.symbols('tau b m g l k1 k2')
theta, theta_dot = sp.symbols('theta theta_dot')
s = sp.Symbol('s')
theta_e, tau_e = sp.symbols('theta_e tau_e')

# Define the nonlinear function f (which is just your theta_ddot)
# Note: we use the corrected gravity sign here!
f = (tau - b * theta_dot - m * g * l * sp.cos(theta) - k1 * theta - k2 * theta**3) / (m * l**2)

print("\n========================================")
print("PART 2.3: LINEARIZE AROUND EQUILIBRIUM")
print("========================================")
# 1. Take the Jacobians (partial derivatives) of f
df_dtheta = sp.diff(f, theta).subs({theta: theta_e, theta_dot: 0, tau: tau_e})
df_dtheta_dot = sp.diff(f, theta_dot).subs({theta: theta_e, theta_dot: 0, tau: tau_e})
df_dtau = sp.diff(f, tau).subs({theta: theta_e, theta_dot: 0, tau: tau_e})

print("The linearized ODE is of the form: theta_ddot = A1*theta_tilde + A2*theta_dot_tilde + B1*tau_tilde")
print("\nA1 (Stiffness term):")
display(Math(sp.latex(sp.Eq(sp.Symbol('A1'), sp.simplify(df_dtheta)))))
print("\nA2 (Damping term):")
display(Math(sp.latex(sp.Eq(sp.Symbol('A2'), sp.simplify(df_dtheta_dot)))))
print("\nB1 (Input term):")
display(Math(sp.latex(sp.Eq(sp.Symbol('B1'), sp.simplify(df_dtau)))))

print("\n========================================")
print("PART 2.5: STATE SPACE MODEL (theta_e = 0)")
print("========================================")
# Substitute theta_e = 0 into our Jacobians
A1_0 = df_dtheta.subs({theta_e: 0})
A2_0 = df_dtheta_dot.subs({theta_e: 0})
B1_0 = df_dtau.subs({theta_e: 0})

# Construct the State-Space Matrices: dx/dt = A*x + B*u
# Where x = [theta_tilde, theta_dot_tilde]^T
A_matrix = sp.Matrix([
    [0, 1],
    [A1_0, A2_0]
])

B_matrix = sp.Matrix([
    [0],
    [B1_0]
])

print("\nA Matrix:")
display(Math(r'A = ' + sp.latex(A_matrix)))
print("\nB Matrix:")
display(Math(r'B = ' + sp.latex(B_matrix)))


print("\n========================================")
print("PART 2.4: TRANSFER FUNCTION (theta_e = 0)")
print("========================================")
# To find the transfer function H(s) = C * (sI - A)^-1 * B
# C matrix assumes we are measuring the angle (theta)
C_matrix = sp.Matrix([[1, 0]])

# Create the s*I matrix
I = sp.eye(2) # 2x2 identity matrix
sI = s * I

# Calculate (sI - A)^-1
resolvent = (sI - A_matrix).inv()

# Calculate Transfer Function: C * resolvent * B
H_s = C_matrix * resolvent * B_matrix

print("\nTransfer Function H(s) = Theta(s) / Tau(s):")
display(Math(sp.latex(sp.Eq(sp.Symbol('H(s)'), sp.simplify(H_s[0])))))
print("\nDon't forget to get s^2 coefficient in denominator to be 1 (monic form) for final exam!")
print("\nNote: The denominator of H(s) is the characteristic polynomial of the system, which determines stability and natural frequencies.")
