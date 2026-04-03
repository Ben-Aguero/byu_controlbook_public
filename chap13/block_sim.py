# 3rd-party
import numpy as np
# local (controlbook)
from case_studies import common, E_blockbeam

blockbeam = E_blockbeam.Dynamics()
controller = E_blockbeam.ControllerSSIDO()

z_ref = common.SignalGenerator(amplitude=0.15, frequency=0.03, y_offset=0.25)  # position ref in meters

time, x_hist, u_hist, r_hist, xhat_hist, *_ = common.run_simulation(
    blockbeam,
    [z_ref],
    controller,
    controller_input="measurement",   # observer uses measured outputs, not full state
    t_final=50,
    dt=E_blockbeam.params.ts,
)

viz = E_blockbeam.Visualizer(time, x_hist, u_hist, r_hist, xhat_hist)
viz.plot()
viz.animate()