# 3rd-party
import numpy as np

# local (controlbook)
from case_studies import common, F_vtol

# alias for parameters
P = F_vtol.params

vtol = F_vtol.Dynamics(alpha=0.2)
# controller = F_vtol.ControllerSSIDO(use_single_system=True)
controller = F_vtol.ControllerSSIDO(use_single_system=False)

z_ref = common.SignalGenerator(amplitude=3.0, frequency=0.04, y_offset=5.0)
h_ref = common.SignalGenerator(amplitude=2.0, frequency=0.03, y_offset=5.0)
refs = [z_ref, h_ref]

d_FT = np.array([2.0, 0.5])  # force and torque disturbance
d = P.mixer @ d_FT

z_noise = common.SignalGenerator(amplitude=0.01)
h_noise = common.SignalGenerator(amplitude=0.01)
theta_noise = common.SignalGenerator(amplitude=0.01)
y_noise = [z_noise, h_noise, theta_noise]

time, x_hist, u_hist, r_hist, xhat_hist, d_hist, dhat_hist = common.run_simulation(
    vtol,
    refs,
    controller,
    controller_input="measurement",
    input_disturbance=d,
    output_noise=y_noise,
    t_final=60,
    dt=P.ts,
)

viz = F_vtol.Visualizer(
    time,
    x_hist,
    u_hist,
    r_hist,
    xhat_hist,
    d_hist,
    dhat_hist,
    convert_to_F_tau=True,
)
viz.plot()
viz.animate()
