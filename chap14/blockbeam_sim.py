# 3rd-party
import numpy as np

# local (controlbook)
from case_studies import common, E_blockbeam

blockbeam = E_blockbeam.Dynamics(0.2)
controller = E_blockbeam.ControllerSSIDO()

z_ref = common.SignalGenerator(amplitude=0.15, frequency=0.03, y_offset=0.25)
d_force = np.array([0.5])  # works with 1.5
z_noise = common.SignalGenerator(amplitude=0.001)
theta_noise = common.SignalGenerator(amplitude=0.001)

time, x_hist, u_hist, r_hist, xhat_hist, d_hist, dhat_hist = common.run_simulation(
    blockbeam,
    [z_ref],
    controller,
    controller_input="measurement",
    input_disturbance=d_force,
    output_noise=[z_noise, theta_noise],
    t_final=60,
    dt=E_blockbeam.params.ts,
)

viz = E_blockbeam.Visualizer(
    time,
    x_hist,
    u_hist,
    r_hist,
    xhat_hist,
    d_hist,
    dhat_hist,
)
viz.plot()
# viz.animate()
