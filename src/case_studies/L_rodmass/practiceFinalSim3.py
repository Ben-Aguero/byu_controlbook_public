# %%
"""
Practice Final Exam - Part 3: PID Control
Rod-Mass System

This script demonstrates PID control with and without parameter uncertainty.
- First run: PD control (no integrator needed) with nominal parameters
- Second run: PID control with 10% parameter uncertainty
"""

# 3rd-party
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from IPython.display import Math, display

# local (controlbook)
from case_studies import common, L_rodmass


# Reference signal - 20 degree square wave at 0.1 Hz
reference = common.SignalGenerator(amplitude=20*np.pi/180, frequency=0.1)

# TODO: Implement the PID controller (or PD and then PID controller) 
# Note, PD is just PID with ki=0
controller_pd = L_rodmass.ControllerPID(ki=0)
# TODO: Instantiate system with nominal parameters and define the controller to use here (PD control for nominal case):
system_pd = L_rodmass.Dynamics(alpha=0.0)  # no parameter uncertainty
time_pd, x_pd, u_pd, r_pd, xhat_pd, *_ = common.run_simulation(
    system_pd,
    [reference],
    controller_pd,
    controller_input="measurement",
    t_final=20.0,
    dt=L_rodmass.params.ts
)


# Visualize (plots only - animation in final section)
# viz_pd = L_rodmass.Visualizer(time_pd, x_pd, u_pd, r_pd, xhat_pd)
# viz_pd.plot()
# viz_pd.animate()


#=========================================================================
# Part 3.6: PID Control with 10% Parameter Uncertainty
#=========================================================================
print("\n--- Part 3.6: PID Control with 10% Uncertainty ---")

# TODO: Instantiate system with 10% parameter uncertainty and define the controller to use here (PID control for uncertain case):
system_pid = L_rodmass.Dynamics(alpha=0.1)  # 10% parameter uncertainty
controller_pid = L_rodmass.ControllerPID(ki=0.125)  # PID controller with integral action

time_pid, x_pid, u_pid, r_pid, xhat_pid, *_ = common.run_simulation(
    system_pid,
    [reference],
    controller_pid,
    controller_input="measurement",
    t_final=20.0,
    dt=L_rodmass.params.ts
)

# Visualize
# viz_pid = L_rodmass.Visualizer(time_pid, x_pid, u_pid, r_pid, xhat_pid)
# viz_pid.plot()
# viz_pid.animate()

# Define symbols
s, kp, kd, m, l, b, k1 = sp.symbols('s k_p k_d m l b k_1')
tau_max, step_deg = sp.symbols('tau_max step_deg')
zeta, wn = sp.symbols('zeta omega_n')

print("========================================")
print("PART 3.2: CLOSED-LOOP TRANSFER FUNCTION")
print("========================================")
# Plant TF from Part 2.4 (H(s) = Theta(s) / Tau(s))
# H(s) = (1/ml^2) / (s^2 + (b/ml^2)s + (k1/ml^2))
P_s = (1 / (m * l**2)) / (s**2 + (b / (m * l**2)) * s + (k1 / (m * l**2)))
P_s = sp.simplify(P_s)

# Controller logic: u = kp*(r - y) - kd*s*y  (Derivative on measurement)
# Closed loop Y(s)/R(s) = (P_s * kp) / (1 + P_s * kp + P_s * kd * s)
H_cl = (P_s * kp) / (1 + P_s * kp + P_s * kd * s)
H_cl = sp.simplify(H_cl)

# Make it monic (s^2 coefficient = 1)
num, denom = H_cl.as_numer_denom()
s2_coeff = denom.coeff(s, 2)
H_cl_monic = sp.Mul(num / s2_coeff, 1 / sp.expand(denom / s2_coeff), evaluate=False)

display(Math(r'\frac{\Theta(s)}{\Theta_r(s)} = ' + sp.latex(H_cl_monic)))

print("\n========================================")
print("PART 3.3: FIND PROPORTIONAL GAIN (kp)")
print("========================================")
# The control effort at t=0 for a step input is u(0) = kp * error(0).
# We want u(0) = tau_max when error(0) = 20 degrees (converted to radians).
step_rad = step_deg * sp.pi / 180
kp_eq = sp.Eq(tau_max, kp * step_rad)
kp_sol = sp.solve(kp_eq, kp)[0]

display(Math(r'k_p = ' + sp.latex(kp_sol)))

# Plug in the actual numbers
kp_val = float(kp_sol.subs({tau_max: 3.0, step_deg: 20}))
print(f"Calculated kp value: {kp_val:.4f}")

print("\n========================================")
print("PART 3.4: FIND OMEGA_N AND KD")
print("========================================")
# Desired characteristic equation: s^2 + 2*zeta*wn*s + wn^2
# Actual characteristic equation (from denominator of H_cl_monic)
# s^2 + ((b + kd)/(m*l^2))*s + ((k1 + kp)/(m*l^2))

# Match the wn^2 term: wn^2 = (k1 + kp) / (m*l^2)
wn_eq = sp.Eq(wn**2, (k1 + kp) / (m * l**2))
wn_sol = sp.solve(wn_eq, wn)[1] # Take the positive root
display(Math(r'\omega_n = ' + sp.latex(wn_sol)))

# Match the 2*zeta*wn*s term: 2*zeta*wn = (b + kd) / (m*l^2)
kd_eq = sp.Eq(2 * zeta * wn_sol, (b + kd) / (m * l**2))
kd_sol = sp.solve(kd_eq, kd)[0]
display(Math(r'k_d = ' + sp.latex(kd_sol)))

# Plug in the actual numbers (m=0.1, l=0.25, b=0.1, k1=0.02, zeta=0.9, kp=kp_val)
params = {m: 0.1, l: 0.25, b: 0.1, k1: 0.02, zeta: 0.9, kp: kp_val}
wn_val = float(wn_sol.subs(params))
kd_val = float(kd_sol.subs(params))
print(f"Calculated wn value: {wn_val:.4f} rad/s")
print(f"Calculated kd value: {kd_val:.4f}")
# %%
