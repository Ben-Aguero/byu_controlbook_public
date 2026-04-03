# 3rd-party
import numpy as np
import matplotlib.pyplot as plt

# local (controlbook)
from case_studies import common, H_hummingbird

# Load parameters
P = H_hummingbird.params

# Initialize dynamics and controllers
hummingbird = H_hummingbird.Dynamics(alpha=0.2)
ctrl_lon = H_hummingbird.ControllerLonPD()
ctrl_lat = H_hummingbird.ControllerFullPD()

print(f"Longitudinal - Proportional Gain (kp): {ctrl_lon.kp:.4f}")
print(f"Longitudinal - Derivative Gain (kd):   {ctrl_lon.kd:.4f}")
print(f"Roll  - kp_phi: {ctrl_lat.kp_phi:.4f},  kd_phi: {ctrl_lat.kd_phi:.4f}")
print(f"Yaw   - kp_psi: {ctrl_lat.kp_psi:.4f},  kd_psi: {ctrl_lat.kd_psi:.4f}")

km = (P.m1 * P.ell1 + P.m2 * P.ell2) * P.g / P.ellT

# Reference signal generators
# Pitch held at zero - longitudinal controller just maintains equilibrium
# Yaw: ±20 degrees, 0.05 Hz - outer loop rolls to reach yaw, then rolls back
psi_ref_gen = common.SignalGenerator(amplitude=np.radians(20.0), frequency=0.05, y_offset=0)

# Ensure initial state is zeroed out
hummingbird.state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

# Simulation Setup
time = np.arange(start=0.0, stop=60.0, step=P.ts, dtype=np.float64)
x_hist = [hummingbird.state]
u_hist = []
r_hist = []

# Get initial reference to match history lengths
psi_r_init = psi_ref_gen.square(0.0)
r_init = np.zeros(6)
r_init[2] = psi_r_init
r_hist.append(r_init)

# Simulation Loop
for t in time[1:]:
    # 1. Get Reference Signals
    theta_r = 0.0
    psi_r   = psi_ref_gen.square(t)

    # 2. Longitudinal controller gives [u_l, u_r] with tau=0
    #    Recover F so we can re-mix with lateral torque
    u_lon = ctrl_lon.update(theta_r, hummingbird.state)
    F = km * (u_lon[0] + u_lon[1])

    # 3. Successive loop closure: outer yaw loop commands roll, inner roll loop
    #    commands torque. Roll tilts until yaw reaches target, then rolls back.
    tau = ctrl_lat.update(psi_r, hummingbird.state)

    # 4. Mix F and tau into PWM commands (Eq. 4.11-4.12)
    u_l = (F + tau / P.d) / (2.0 * km)
    u_r = (F - tau / P.d) / (2.0 * km)
    u_pwm = np.array([np.clip(u_l, 0.0, 1.0), np.clip(u_r, 0.0, 1.0)])

    # 5. Update Dynamics
    hummingbird.update(u_pwm)

    # 6. Store Data
    u_hist.append(u_pwm)
    x_hist.append(hummingbird.state)

    # Store reference vector
    r_state = np.zeros(6)
    r_state[2] = psi_r
    r_hist.append(r_state)

# Convert lists to numpy arrays for the visualizer
x_hist = np.array(x_hist)
u_hist = np.array(u_hist)
r_hist = np.array(r_hist)

# Visualization
viz = H_hummingbird.Visualizer(time, x_hist, u_hist, r_hist=r_hist)
viz.animate()