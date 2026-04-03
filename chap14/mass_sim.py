# 3rd-party
import numpy as np

# local (controlbook)
from case_studies import common, D_mass

# D.14: Add alpha=0.2 representing 20% plant parameter inaccuracy 
mass = D_mass.Dynamics(alpha=0.2)

# Use our controller with the newly implemented Disturbance Observer
controller = D_mass.ControllerSSIDO()

# Command reference, 0.05 Hz square/sine wave for example
z_ref = common.SignalGenerator(amplitude=1.0, frequency=0.05)

# D.14 specified constant input disturbance and noise
d_force = np.array([0.25])
z_noise = common.SignalGenerator(amplitude=0.001)

time, x_hist, u_hist, r_hist, xhat_hist, d_hist, dhat_hist = common.run_simulation(
    mass,
    [z_ref],
    controller,
    controller_input="measurement",
    input_disturbance=d_force,
    output_noise=[z_noise],
    t_final=40,
    dt=D_mass.params.ts,
)

viz = D_mass.Visualizer(time, x_hist, u_hist, r_hist, xhat_hist, d_hist, dhat_hist)
viz.plot()
viz.animate()