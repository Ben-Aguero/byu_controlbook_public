# 3rd-party
import numpy as np

# local (controlbook)
from case_studies import common, D_mass


mass = D_mass.Dynamics()
controller = D_mass.ControllerSSIDO()
# Reference signal (Position in meters, so amplitude is linear, not radians)
z_ref = common.SignalGenerator(amplitude=0.5, frequency=0.05)

# The unmodeled constant input disturbance (e.g., a 0.25 Newton constant force)
d_force = np.array([0.25])

# Run the simulation
time, x_hist, u_hist, r_hist, xhat_hist, d_hist, *_ = common.run_simulation(
    mass,
    [z_ref],
    controller,
    controller_input="measurement",  # Crucial: Tells sim to pass only 'y' to controller.update()
    input_disturbance=d_force,       # Injects the true disturbance into the plant dynamics
    t_final=20,
    dt=D_mass.params.ts,
)

# Visualize the results
viz = D_mass.Visualizer(time, x_hist, u_hist, r_hist, xhat_hist, d_hist)
viz.plot()
viz.animate()