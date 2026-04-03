# 3rd-party
import numpy as np
import matplotlib.pyplot as plt

# local (controlbook)
from case_studies import common, H_hummingbird

# Load parameters
P = H_hummingbird.params

# ── H.10: 20% model uncertainty ──────────────────────────────────────────────
hummingbird = H_hummingbird.Dynamics(alpha=0.2)

# ── Single combined PID controller (replaces ctrl_lon + ctrl_lat) ────────────
ctrl = H_hummingbird.ControllerPID(
    ki_psi=0.01,
    ki_theta=0.35,
    int_limit_theta=25.0,
    tr_theta=0.5, 
    tr_psi=0.8
)

print(f"Longitudinal - kp: {ctrl.kp_theta:.4f}  kd: {ctrl.kd_theta:.4f}  ki: {ctrl.ki_theta:.4f}")
print(f"Roll         - kp: {ctrl.kp_phi:.4f}    kd: {ctrl.kd_phi:.4f}")
print(f"Yaw          - kp: {ctrl.kp_psi:.4f}    kd: {ctrl.kd_psi:.4f}    ki: {ctrl.ki_psi:.4f}")

# Reference signal generators
psi_ref_gen = common.SignalGenerator(amplitude=np.radians(20.0), frequency=0.05, y_offset=0)
theta_ref_gen = common.SignalGenerator(amplitude=np.radians(15.0), frequency=0.07, y_offset=0)

# Ensure initial state is zeroed out
hummingbird.state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

# ── H.10: constant disturbance step (0.05 N on each motor = 0.1 N total) ─────
disturbance = np.array([0.05, 0.05]) / ctrl.km  # convert N → PWM units

# Simulation Setup
time  = np.arange(start=0.0, stop=60.0, step=P.ts, dtype=np.float64)
x_hist = [hummingbird.state]
u_hist = []
r_hist = []

psi_r_init    = psi_ref_gen.square(0.0)
r_init        = np.zeros(6)
r_init[2]     = psi_r_init
r_hist.append(r_init)

# Simulation Loop
for t in time[1:]:
    # 1. Reference signals
    theta_r = theta_ref_gen.square(t)
    psi_r   = psi_ref_gen.square(t)

    # 2. Combined PID controller → [u_l, u_r] (mixing is done internally)
    u_pwm = ctrl.update(theta_r, psi_r, hummingbird.state)

    # 3. H.10: add disturbance step and re-clip to valid PWM range
    u_pwm = np.clip(u_pwm + disturbance, 0.0, 1.0)

    # 4. Update dynamics
    hummingbird.update(u_pwm)

    # 5. Store data
    u_hist.append(u_pwm)
    x_hist.append(hummingbird.state)

    r_state    = np.zeros(6)
    r_state[2] = psi_r
    r_state[1] = theta_r
    r_hist.append(r_state)

# Convert to arrays for the visualizer
x_hist = np.array(x_hist)
u_hist = np.array(u_hist)
r_hist = np.array(r_hist)

print(f"kp_theta: {ctrl.kp_theta:.4f}")
print(f"kd_theta: {ctrl.kd_theta:.4f}")
print(f"ki_theta: {ctrl.ki_theta:.4f}")
print(f"km:       {ctrl.km:.4f}")
print(f"disturbance PWM per motor: {0.05/ctrl.km:.4f}")

# Visualization
viz = H_hummingbird.Visualizer(time, x_hist, u_hist, r_hist=r_hist)
viz.animate()