# 3rd-party
import numpy as np

# local (controlbook)
from case_studies import common, F_vtol
from case_studies.F_vtol.ssi_dist_obs_controller import VTOLControllerSSIDO

vtol       = F_vtol.Dynamics()
controller = VTOLControllerSSIDO()

# Reference signals: [z_lateral, h_altitude]
z_ref = common.SignalGenerator(amplitude=4.0, frequency=0.05)
h_ref = common.SignalGenerator(amplitude=3.0, frequency=0.03)
refs  = [z_ref, h_ref]

# F.13(e): uncomment to add input disturbances (force=1.0, torque=0.1)
# converted to rotor forces via mixer: [fr, fl] = mixer @ [F, tau]
# d_rotor = F_vtol.params.mixer @ np.array([1.0, 0.1])
d_rotor = np.array([0.0, 0.0])   # no disturbance for F.13(a)-(d)

time, x_hist, u_hist, r_hist, xhat_hist, d_hist, *_ = common.run_simulation(
    vtol,
    refs,
    controller,
    controller_input="measurement",
    input_disturbance=d_rotor,
    t_final=50,
    dt=F_vtol.params.ts,
)

viz = F_vtol.Visualizer(time, x_hist, u_hist, r_hist, xhat_hist, d_hist)
viz.plot()
viz.animate()